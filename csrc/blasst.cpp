#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <hip/hip_runtime.h>
#if __has_include(<ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>)
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#else
#include <c10/hip/HIPStream.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
using torch::Tensor;
using Word = unsigned short;
using Packed = short __attribute__((ext_vector_type(4)));
using Fragment = float __attribute__((ext_vector_type(4)));
constexpr int kDim = 128;
constexpr double kLog2E = 1.4426950408889634074;
constexpr int kWave = 64;
constexpr int kMatrix = 16;
constexpr int kTile = 64;
constexpr int kPrefillTile = 32;
constexpr int kDecodeTile = 32;
constexpr int kPrefillRows = 128;
constexpr int kVoteRows = 32;
constexpr int kPartialSize = kDim + 2;
constexpr int kMaxSplits = 128;
// Padding shifts adjacent token rows across LDS banks during P * V.
constexpr int kLdsStride = kDim + 8;

int decode_splits(int batch, int query_heads, int kv_heads) {
    if (batch == 0 || kv_heads == 0) return 1;
    const int groups = batch * kv_heads;
    const int ratio = query_heads / kv_heads;
    // Small batches need more splits per KV group to fill the GPU.
    const int split_budget = ratio > 4 && groups >= 256 ? 6 * groups
        : (groups <= 32 ? 576 : (ratio <= 4 ? 4096 : 1792));
    // Score boundaries must be independent of spare block-table capacity.
    return std::clamp((split_budget + groups - 1) / groups, 1, kMaxSplits);
}

struct Layout {
    int64_t batch;
    int64_t token;
    int64_t head;
    int64_t dim;

    __device__ int64_t offset(int b, int t, int h) const {
        return b * batch + t * token + h * head;
    }
};

Layout layout(const Tensor& tensor) {
    if (tensor.dim() == 3) {
        return {tensor.stride(0), 0, tensor.stride(1), tensor.stride(2)};
    }
    return {tensor.stride(0), tensor.stride(1), tensor.stride(2), tensor.stride(3)};
}

struct Attention {
    const Word *q, *k, *v;
    Word* output;
    Word* packed_keys;
    Word* packed_values;
    Layout q_layout, k_layout, v_layout, out_layout;
    const int *pages, *lengths;
    int64_t page_batch, page_token, length_stride;
    int query_heads, kv_heads, length, splits;
    float scale, prefill_log_threshold;
    double threshold;
    float* partial;
    unsigned long long* stats;
    int64_t stats_stride;
};

__device__ __forceinline__ Word to_bf16(float x) {
    unsigned bits = __float_as_uint(x);
    return static_cast<Word>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ Packed load4(const Word* base, int64_t stride) {
    Packed packed;
    if (stride == 1) {
        __builtin_memcpy(&packed, base, sizeof(packed));
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) packed[i] = static_cast<short>(base[i * stride]);
    }
    return packed;
}

// Every LDS fragment begins at a four-word boundary.
__device__ __forceinline__ Packed load4_aligned(const Word* base) {
    Packed packed;
    __builtin_memcpy(&packed, __builtin_assume_aligned(base, sizeof(packed)), sizeof(packed));
    return packed;
}

template<int Threads, int Tile>
__device__ __forceinline__ void stage_kv(Word* tile, const Word* input, Layout strides,
                         int page, int first, int head, int count) {
    constexpr int copy_width = 8;
    constexpr int chunks_per_row = kDim / copy_width;
    static_assert(Tile * chunks_per_row % Threads == 0);
    const auto base = strides.offset(page, first, head);
    const Word* first_row = input + base;
    if (count == Tile && strides.dim == 1 && (strides.token % copy_width) == 0
        && (reinterpret_cast<uintptr_t>(first_row) & 15u) == 0) {
        #pragma unroll
        for (int slice = 0; slice < Tile * chunks_per_row / Threads; ++slice) {
            const int chunk = slice * Threads + threadIdx.x;
            const int token = chunk / chunks_per_row;
            const int dim = (chunk % chunks_per_row) * copy_width;
            void* dst = __builtin_assume_aligned(tile + token * kLdsStride + dim, 16);
            const void* src = __builtin_assume_aligned(first_row + token * strides.token + dim, 16);
            __builtin_memcpy(dst, src, copy_width * sizeof(Word));
        }
        return;
    }
    #pragma unroll 4
    for (int slice = 0; slice < Tile * chunks_per_row / Threads; ++slice) {
        const int chunk = slice * Threads + threadIdx.x;
        const int token = chunk / chunks_per_row;
        const int dim = (chunk % chunks_per_row) * copy_width;
        Word* dst = tile + token * kLdsStride + dim;
        const Word* src = token < count
            ? input + base + token * strides.token + dim * strides.dim
            : nullptr;
        if (src && strides.dim == 1) {
            void* aligned_dst = __builtin_assume_aligned(dst, 16);
            if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
                __builtin_memcpy(aligned_dst, __builtin_assume_aligned(src, 16), copy_width * sizeof(Word));
            } else {
                __builtin_memcpy(aligned_dst, src, copy_width * sizeof(Word));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < copy_width; ++i) dst[i] = src ? src[i * strides.dim] : 0;
        }
    }
}

// Pack the matrix operands in the order that lanes read them from LDS.
// Every Q block that visits this tile reuses the packed K and V.
template<int Tile, bool Values>
__global__ void pack_prefill(Attention args) {
    constexpr int threads = 256;
    constexpr int dimensions = kDim / kMatrix;
    constexpr int width = 4;
    alignas(16) __shared__ Word original[Tile][kLdsStride];
    const int b = blockIdx.z;
    const int head = blockIdx.y;
    const int tile = blockIdx.x;
    const int first = tile * Tile;
    const int tiles = (args.length + Tile - 1) / Tile;
    const int count = min(Tile, args.length - first);
    stage_kv<threads, Tile>(&original[0][0], Values ? args.v : args.k,
                            Values ? args.v_layout : args.k_layout, b, first, head, count);
    __syncthreads();

    Word* dst = (Values ? args.packed_values : args.packed_keys)
        + ((static_cast<int64_t>(b) * args.kv_heads + head) * tiles + tile) * kDim * Tile;
    #pragma unroll
    for (int slice = 0; slice < Tile * kDim / width / threads; ++slice) {
        const int chunk = slice * threads + threadIdx.x;
        const int lane = chunk % kWave;
        constexpr int key_blocks = Tile / kMatrix;
        const int fragment = chunk / kWave;
        const int block = Values ? fragment / dimensions : fragment % key_blocks;
        const int d = Values ? fragment % dimensions : fragment / key_blocks;
        Packed value;
        if constexpr (Values) {
            const int key = block * kMatrix + (lane / kMatrix) * width;
            const int dim = d * kMatrix + lane % kMatrix;
            #pragma unroll
            for (int i = 0; i < width; ++i) value[i] = original[key + i][dim];
        } else {
            const int key = block * kMatrix + lane % kMatrix;
            const int dim = d * kMatrix + (lane / kMatrix) * width;
            value = load4_aligned(&original[key][dim]);
        }
        __builtin_memcpy(__builtin_assume_aligned(dst + chunk * width, 8), &value, sizeof(value));
    }
}

template<int Threads, int Tile>
__device__ __forceinline__ void stage_packed_tile(Word* dst, const Word* src) {
    constexpr int width = 8;
    #pragma unroll
    for (int slice = 0; slice < kDim * Tile / width / Threads; ++slice) {
        const int chunk = slice * Threads + threadIdx.x;
        __builtin_memcpy(__builtin_assume_aligned(dst + chunk * width, 16),
                         __builtin_assume_aligned(src + chunk * width, 16), width * sizeof(Word));
    }
}

template<int Distance>
__device__ __forceinline__ float rotate_row(float value) {
    constexpr int row_rotate = 0x120 + Distance;
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(value), row_rotate, 0xf, 0xf, false));
}

__device__ __forceinline__ float row_max(float x) {
    x = fmaxf(x, rotate_row<8>(x));
    x = fmaxf(x, rotate_row<4>(x));
    x = fmaxf(x, rotate_row<2>(x));
    return fmaxf(x, rotate_row<1>(x));
}

__device__ __forceinline__ float row_sum(float x) {
    x += rotate_row<8>(x);
    x += rotate_row<4>(x);
    x += rotate_row<2>(x);
    return x + rotate_row<1>(x);
}

__device__ __forceinline__ Fragment mfma(Packed a, Packed b, Fragment c) {
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
}

template<int Tile>
__device__ __forceinline__ void load_decode_keys(
        Packed (&fragments)[Tile / kMatrix][kDim / kMatrix], const Attention& args,
        int b, int kv_head, int length, int tile, int col, int row_first) {
    const int token_first = tile * Tile;
    const int count = min(Tile, length - token_first);
    const int page = args.pages[b * args.page_batch + (token_first / kTile) * args.page_token];
    const Word* first = args.k + args.k_layout.offset(page, token_first % kTile, kv_head);
    const bool aligned_keys = args.k_layout.dim == 1 && (args.k_layout.token % 4) == 0
        && (reinterpret_cast<uintptr_t>(first) & 7u) == 0;
    if (count == Tile && aligned_keys) {
        #pragma unroll
        for (int block = 0; block < Tile / kMatrix; ++block) {
            const int key = block * kMatrix + col;
            const Word* row = first + key * args.k_layout.token + row_first;
            #pragma unroll
            for (int d = 0; d < kDim / kMatrix; ++d) {
                fragments[block][d] = load4_aligned(row + d * kMatrix);
            }
        }
        return;
    }
    #pragma unroll
    for (int block = 0; block < Tile / kMatrix; ++block) {
        const int key = block * kMatrix + col;
        #pragma unroll
        for (int d = 0; d < kDim / kMatrix; ++d) {
            Packed value{};
            if (key < count) {
                const auto offset = key * args.k_layout.token
                    + (d * kMatrix + row_first) * args.k_layout.dim;
                value = aligned_keys ? load4_aligned(first + offset)
                                     : load4(first + offset, args.k_layout.dim);
            }
            fragments[block][d] = value;
        }
    }
}

// One wave handles up to 16 rows. Prefill pairs two waves for its shared vote.
template<bool Causal, bool Count, int Tile, bool Dense = false, int GroupRows = 0, int VoteRows = kVoteRows>
__global__ __launch_bounds__(Causal ? kPrefillRows / kMatrix * kWave : kWave)
void attention_kernel(Attention args) {
    constexpr int tile_size = Tile;
    constexpr int waves = Causal ? kPrefillRows / kMatrix : 1;
    alignas(16) __shared__ Word kv_tile[tile_size][kLdsStride];
    alignas(16) __shared__ Word prefill_values[Causal ? tile_size * kDim : 1];
    Word* value_tile = Causal ? prefill_values : &kv_tile[0][0];
    alignas(8) __shared__ Word weights[waves][kMatrix][tile_size + (Causal ? 4 : 8)];
    __shared__ unsigned wave_keep_mask;
    const int wave = threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    constexpr int vote_waves = VoteRows / kMatrix;
    const int vote_wave_first = wave / vote_waves * vote_waves;
    const bool count_owner = lane == 0 && (!Causal || wave == vote_wave_first);
    const int col = lane % kMatrix;
    const int row_first = (lane / kMatrix) * 4;
    const int b = blockIdx.y;
    const int group_size = args.query_heads / args.kv_heads;
    const int group_rows = GroupRows != 0 ? GroupRows : (group_size <= kMatrix ? group_size : 1);
    const int q_head = Causal ? blockIdx.x : blockIdx.x * group_rows;
    const int kv_head = GroupRows != 0 ? blockIdx.x : q_head / group_size;
    const int length = Causal ? args.length : args.lengths[b * args.length_stride];
    // Schedule the longer causal blocks first to shorten the tail of the launch.
    const int query_block = Causal ? static_cast<int>(gridDim.z - 1 - blockIdx.z)
                                   : static_cast<int>(blockIdx.z);
    const int q_first = Causal ? query_block * kPrefillRows + wave * kMatrix : 0;
    const int q_count = Causal ? max(0, min(kMatrix, length - q_first)) : group_rows;
    const int split = Causal ? 0 : query_block;
    const int tile_count = (length + tile_size - 1) / tile_size;
    const int tiles_per_split = (tile_count + args.splits - 1) / args.splits;
    const int tile_first = split * tiles_per_split;
    const int tile_end = Causal ? min(tile_count, (query_block * kPrefillRows +
                        kPrefillRows + tile_size - 1) / tile_size)
                       : min(tile_count, tile_first + tiles_per_split);
    float threshold = Dense ? -INFINITY : args.prefill_log_threshold;
    if constexpr (!Causal && !Dense) {
        threshold = args.threshold > 0 && args.threshold < length
                  ? static_cast<float>(log2(args.threshold / length)) : -INFINITY;
    }
    // The seed tile only supplies a maximum for voting in later decode splits.
    const bool seed = !Causal && !Dense && split > 0 && tile_first < tile_end && threshold != -INFINITY;

    Packed query[kDim / kMatrix] = {};
    if (col < q_count) {
        const Word* q_row = args.q + args.q_layout.offset(
            b, Causal ? q_first + col : 0, Causal ? q_head : q_head + col);
        const bool aligned = args.q_layout.dim == 1 && (reinterpret_cast<uintptr_t>(q_row) & 7u) == 0;
        if (aligned) {
            #pragma unroll
            for (int d = 0; d < kDim / kMatrix; ++d) {
                query[d] = load4_aligned(q_row + d * kMatrix + row_first);
            }
        } else {
            #pragma unroll
            for (int d = 0; d < kDim / kMatrix; ++d) {
                query[d] = load4(q_row + (d * kMatrix + row_first) * args.q_layout.dim,
                                 args.q_layout.dim);
            }
        }
    }

    Fragment maximum = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    Fragment denominator = {};
    Fragment output[kDim / kMatrix] = {};
    unsigned skipped = 0;
    unsigned total = 0;

    Packed keys[Causal ? 1 : tile_size / kMatrix][Causal ? 1 : kDim / kMatrix];
    if constexpr (!Causal) {
        if (tile_first < tile_end) {
            load_decode_keys<Tile>(keys, args, b, kv_head, length, seed ? 0 : tile_first, col, row_first);
        }
    }
    if constexpr (Causal && Dense) {
        if (tile_first < tile_end) {
            const auto first_offset = ((static_cast<int64_t>(b) * args.kv_heads + kv_head)
                                       * tile_count + tile_first) * kDim * Tile;
            stage_packed_tile<waves * kWave, Tile>(&kv_tile[0][0], args.packed_keys + first_offset);
        }
    }
    if constexpr (Causal && !Dense) {
        if (threadIdx.x == 0) wave_keep_mask = 0;
    }
    for (int loop = tile_first - int(seed); loop < tile_end; ++loop) {
        const bool seed_only = loop < tile_first;
        const int tile = seed_only ? 0 : loop;
        const int token_first = tile * tile_size;
        const int key_count = min(tile_size, length - token_first);
        const int page = Causal ? b
            : args.pages[b * args.page_batch + (token_first / kTile) * args.page_token];
        const int key_start = Causal ? token_first : token_first % kTile;
        const auto packed_offset = ((static_cast<int64_t>(b) * args.kv_heads + kv_head)
                                    * tile_count + tile) * kDim * Tile;
        if constexpr (Causal) {
            if constexpr (!Dense) {
                stage_packed_tile<waves * kWave, Tile>(&kv_tile[0][0], args.packed_keys + packed_offset);
            }
            __syncthreads();
        }
        Fragment score[tile_size / kMatrix] = {};
        #pragma unroll
        for (int d = 0; d < kDim / kMatrix; ++d) {
            #pragma unroll
            for (int key_block = 0; key_block < tile_size / kMatrix; ++key_block) {
                Packed key_fragment;
                if constexpr (Causal) {
                    key_fragment = load4_aligned(&kv_tile[0][0] + ((d * (tile_size / kMatrix) + key_block) * kWave + lane) * 4);
                } else {
                    key_fragment = keys[key_block][d];
                }
                score[key_block] = mfma(query[d], key_fragment, score[key_block]);
            }
        }
        if constexpr (!Causal) {
            if (loop + 1 < tile_end) {
                load_decode_keys<Tile>(keys, args, b, kv_head, length, loop + 1, col, row_first);
            }
        }

        const bool full_tile = q_count == kMatrix && key_count == tile_size
            && (!Causal || token_first + tile_size <= q_first);
        Fragment tile_max;
        bool keep = false;
        if constexpr (Causal) {
            if (full_tile) {
                #pragma unroll
                for (int row = 0; row < 4; ++row) {
                    float best = -INFINITY;
                    #pragma unroll
                    for (int key_block = 0; key_block < tile_size / kMatrix; ++key_block) {
                        const float x = score[key_block][row] * (Causal && Dense ? 1.f : args.scale);
                        score[key_block][row] = x;
                        best = fmaxf(best, x);
                    }
                    tile_max[row] = Dense ? best : row_max(best);
                    keep |= tile_max[row] != -INFINITY &&
                            (threshold == -INFINITY || tile_max[row] - maximum[row] >= threshold);
                }
            }
        }
        if (!Causal || !full_tile) {
            #pragma unroll
            for (int row = 0; row < 4; ++row) {
                const int query_row = row_first + row;
                float best = -INFINITY;
                #pragma unroll
                for (int key_block = 0; key_block < tile_size / kMatrix; ++key_block) {
                    const int key = key_block * kMatrix + col;
                    float x = -INFINITY;
                    if (full_tile || (query_row < q_count && key < key_count &&
                        (!Causal || token_first + key <= q_first + query_row))) {
                        x = score[key_block][row] * (Causal && Dense ? 1.f : args.scale);
                    }
                    score[key_block][row] = x;
                    best = fmaxf(best, x);
                }
                tile_max[row] = Dense ? best : row_max(best);
                // A skipped tile cannot raise any row's maximum. A seed sets the
                // scale for later tiles but contributes no probability or output.
                if (seed_only) maximum[row] = tile_max[row];
                keep |= tile_max[row] != -INFINITY &&
                        (threshold == -INFINITY || tile_max[row] - maximum[row] >= threshold);
            }
        }
        bool rescale_wave = false;
        if constexpr (Dense) {
            // Leave an exponent margin above the current maximum so the
            // shared base can be reused without making a probability exceed one.
            bool rebase = false;
            #pragma unroll
            for (int row = 0; row < 4; ++row) {
                const float scaled = Causal ? tile_max[row] * args.scale : tile_max[row];
                rebase |= scaled > maximum[row];
            }
            rescale_wave = __any(rebase);
            if (rescale_wave) {
                #pragma unroll
                for (int row = 0; row < 4; ++row) {
                    const float reduced = row_max(tile_max[row]);
                    tile_max[row] = Causal ? reduced * args.scale + 8.f : reduced;
                }
            } else {
                tile_max = maximum;
            }
        }
        if (seed_only) {
            if constexpr (Causal) __syncthreads();
            continue;
        }

        const int valid_rows = Causal ? max(0, q_count - max(0, token_first - q_first)) : q_count;
        bool keep_group = true;
        bool keep_any = true;
        if (threshold != -INFINITY) {
            const int keep_wave = __any(keep);
            if constexpr (Causal) {
                if (lane == 0 && keep_wave) atomicOr(&wave_keep_mask, 1u << wave);
                __syncthreads();
                const unsigned active = wave_keep_mask;
                constexpr unsigned group_mask = (1u << vote_waves) - 1u;
                keep_group = (active & (group_mask << vote_wave_first)) != 0;
                keep_any = active != 0;
            } else {
                keep_group = keep_wave;
                keep_any = keep_group;
            }
        }
        if constexpr (Count) {
            if (count_owner) {
                const int rows = Causal ? max(0, min(VoteRows, length - q_first)
                                                  - max(0, token_first - q_first))
                                        : q_count;
                total += rows;
                if (!keep_group) skipped += rows;
            }
        }
        if (!keep_any) {
            if constexpr (Causal && !Dense) {
                __syncthreads();
                if (threadIdx.x == 0) wave_keep_mask = 0;
            }
            continue;
        }

        if constexpr (!Causal) {
            stage_kv<waves * kWave, tile_size>(value_tile, args.v, args.v_layout, page, key_start, kv_head, key_count);
        }
        if constexpr (Causal && Dense) {
            stage_packed_tile<waves * kWave, Tile>(value_tile, args.packed_values + packed_offset);
        }
        if (keep_group) {
            Fragment rescale;
            bool changed = false;
            #pragma unroll
            for (int row = 0; row < 4; ++row) {
                const float next = fmaxf(maximum[row], tile_max[row]);
                const bool raised_maximum = maximum[row] < next;
                const float alpha = raised_maximum ? __builtin_amdgcn_exp2f(maximum[row] - next) : 1.f;
                rescale[row] = alpha;
                changed |= raised_maximum;
                // Use a finite exponent base for a fully masked row.
                const float exp_base = Causal && next == -INFINITY ? 0.f : next;
                float sum = 0.f;
                #pragma unroll
                for (int key_block = 0; key_block < tile_size / kMatrix; ++key_block) {
                    const float x = score[key_block][row];
                    float p;
                    if constexpr (Causal && Dense) {
                        #pragma clang fp contract(off)
                        // Match the rounding of the scaled maximum before subtracting it.
                        p = __builtin_amdgcn_exp2f(x * args.scale - exp_base);
                    } else if constexpr (Causal) {
                        p = __builtin_amdgcn_exp2f(x - exp_base);
                    } else {
                        p = x != -INFINITY ? __builtin_amdgcn_exp2f(x - next) : 0.f;
                    }
                    sum += p;
                    // For nonnegative probabilities, round to nearest, with ties upward.
                    const Word probability = Causal && Dense
                        ? static_cast<Word>((__float_as_uint(p) + 0x8000u) >> 16) : to_bf16(p);
                    weights[wave][row_first + row][key_block * kMatrix + col] = probability;
                }
                denominator[row] = fmaf(denominator[row], alpha, sum);
                maximum[row] = next;
            }
            if (Dense ? rescale_wave : __any(changed)) {
                #pragma unroll
                for (int d = 0; d < kDim / kMatrix; ++d) output[d] *= rescale;
            }
        }
        if constexpr (Causal && !Dense) {
            stage_packed_tile<waves * kWave, Tile>(value_tile, args.packed_values + packed_offset);
        }
        __syncthreads();
        if constexpr (Causal && !Dense) {
            if (threadIdx.x == 0 && threshold != -INFINITY) wave_keep_mask = 0;
        }
        if constexpr (Causal && Dense) {
            if (loop + 1 < tile_end) {
                stage_packed_tile<waves * kWave, Tile>(&kv_tile[0][0],
                    args.packed_keys + packed_offset + kDim * Tile);
            }
        }
        if (keep_group && valid_rows > 0) {
            #pragma unroll
            for (int key_block = 0; key_block < tile_size / kMatrix; ++key_block) {
                const int key_first = key_block * kMatrix + row_first;
                const Packed probability = load4_aligned(&weights[wave][col][key_first]);
                #pragma unroll
                for (int d = 0; d < kDim / kMatrix; ++d) {
                    Packed values;
                    if constexpr (Causal) {
                        values = load4_aligned(prefill_values + ((key_block * (kDim / kMatrix) + d) * kWave + lane) * 4);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            values[j] = static_cast<short>(value_tile[(key_first + j) * kLdsStride
                                                                    + d * kMatrix + col]);
                        }
                    }
                    output[d] = mfma(probability, values, output[d]);
                }
            }
        }
        if constexpr (!Causal) __syncthreads();
    }

    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        const int query_row = row_first + row;
        if (query_row >= q_count) break;
        const int h = Causal ? q_head : q_head + query_row;
        // Each lane kept its share under the same running row maximum.
        denominator[row] = row_sum(denominator[row]);
        if (!Causal && args.splits > 1) {
            float* state = args.partial +
                ((static_cast<int64_t>(b) * args.query_heads + h) * args.splits + split) * kPartialSize;
            if (col == 0) {
                state[kDim] = maximum[row];
                state[kDim + 1] = denominator[row];
            }
            #pragma unroll
            for (int d = 0; d < kDim / kMatrix; ++d) state[d * kMatrix + col] = output[d][row];
        } else {
            Word* out_row = args.output + args.out_layout.offset(b, Causal ? q_first + query_row : 0, h);
            const float reciprocal = denominator[row] > 0 ? 1.f / denominator[row] : 0.f;
            #pragma unroll
            for (int d = 0; d < kDim / kMatrix; ++d)
                out_row[(d * kMatrix + col) * args.out_layout.dim] = to_bf16(output[d][row] * reciprocal);
        }
    }
    if constexpr (Count) {
        if (count_owner) {
            atomicAdd(args.stats, static_cast<unsigned long long>(skipped));
            atomicAdd(args.stats + args.stats_stride, static_cast<unsigned long long>(total));
        }
    }
}

__global__ void merge_decode(Attention args) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    const float* row = args.partial +
                       (static_cast<int64_t>(b) * args.query_heads + h) * args.splits * kPartialSize;
    __shared__ float factors[kMaxSplits];
    __shared__ float wave_max[kDim / kWave];
    __shared__ float wave_sum[kDim / kWave];
    const int lane = d % kWave;
    const int wave = d / kWave;
    const float* split = d < args.splits ? row + d * kPartialSize : nullptr;
    const float split_max = split ? split[kDim] : -INFINITY;
    float maximum = split_max;
    #pragma unroll
    for (int shift = kWave / 2; shift > 0; shift /= 2) {
        maximum = fmaxf(maximum, __shfl_xor(maximum, shift, kWave));
    }
    if (lane == 0) wave_max[wave] = maximum;
    __syncthreads();
    maximum = fmaxf(wave_max[0], wave_max[1]);
    const float split_denom = split ? split[kDim + 1] : 0.f;
    const float factor = split_denom > 0.f ? __builtin_amdgcn_exp2f(split_max - maximum) : 0.f;
    if (split) factors[d] = factor;
    float denominator = factor * split_denom;
    #pragma unroll
    for (int shift = kWave / 2; shift > 0; shift /= 2) {
        denominator += __shfl_xor(denominator, shift, kWave);
    }
    if (lane == 0) wave_sum[wave] = denominator;
    __syncthreads();
    denominator = wave_sum[0] + wave_sum[1];
    const float reciprocal = denominator > 0.f ? 1.f / denominator : 0.f;
    float output = 0.f;
    for (int s = 0; s < args.splits; ++s) output += factors[s] * row[s * kPartialSize + d];
    args.output[args.out_layout.offset(b, 0, h) + d * args.out_layout.dim] = to_bf16(output * reciprocal);
}

hipStream_t current_stream() {
#if __has_include(<ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>)
    return c10::hip::getCurrentHIPStreamMasqueradingAsCUDA().stream();
#else
    return c10::hip::getCurrentHIPStream().stream();
#endif
}

void check_launch() {
    const auto status = hipGetLastError();
    TORCH_CHECK(status == hipSuccess, "BLASST HIP kernel launch failed: ", hipGetErrorString(status));
}

Attention make_args(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                    double scale, double threshold, const c10::optional<Tensor>& stats) {
    TORCH_CHECK(threshold >= 0, "threshold_scale_factor must be nonnegative");
    TORCH_CHECK(q.is_cuda() && k.device() == q.device() && v.device() == q.device(),
                "BLASST q, k and v must be on the same GPU");
    TORCH_CHECK(!stats || stats->device() == q.device(), "BLASST stats must be on q's GPU");
    Attention args{};
    args.q = reinterpret_cast<const Word*>(q.data_ptr<c10::BFloat16>());
    args.k = reinterpret_cast<const Word*>(k.data_ptr<c10::BFloat16>());
    args.v = reinterpret_cast<const Word*>(v.data_ptr<c10::BFloat16>());
    args.output = reinterpret_cast<Word*>(out.data_ptr<c10::BFloat16>());
    args.q_layout = layout(q);
    args.k_layout = layout(k);
    args.v_layout = layout(v);
    args.out_layout = layout(out);
    args.query_heads = q.size(-2);
    args.kv_heads = k.size(-2);
    args.scale = static_cast<float>(scale * kLog2E);
    args.threshold = threshold;
    args.splits = 1;
    if (stats) {
        args.stats = reinterpret_cast<unsigned long long*>(stats->data_ptr<int64_t>());
        args.stats_stride = stats->stride(0);
    }
    return args;
}
} // namespace

py::dict blasst_config(int64_t batch, int64_t query_heads, int64_t kv_heads, int64_t /*length*/) {
    py::dict decode, prefill, config;
    const int splits = decode_splits(batch, query_heads, kv_heads);
    decode["Bc"] = kDecodeTile;
    decode["group_heads"] = query_heads / kv_heads <= kMatrix;
    decode["num_splits"] = splits;
    decode["seed_first_tile"] = splits > 1;
    prefill["Br"] = kPrefillRows;
    prefill["Bc"] = kPrefillTile;
    prefill["vote_rows"] = query_heads / kv_heads > 4 ? kMatrix : kVoteRows;
    config["decode"] = decode;
    config["prefill"] = prefill;
    return config;
}

Tensor blasst_decode(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& pages,
                     const Tensor& lengths, double scale, double threshold, c10::optional<Tensor> stats) {
    TORCH_CHECK(q.size(-1) == kDim && k.size(1) == kTile, "BLASST decode requires D=128 and 64-token pages");
    TORCH_CHECK(pages.device() == q.device() && lengths.device() == q.device(),
                "BLASST pages and lengths must be on q's GPU");
    const c10::DeviceGuard guard(q.device());
    Tensor out = torch::empty_like(q);
    Attention args = make_args(q, k, v, out, scale, threshold, stats);
    if (q.size(0) == 0) return out;
    args.pages = pages.data_ptr<int>();
    args.lengths = lengths.data_ptr<int>();
    args.page_batch = pages.stride(0);
    args.page_token = pages.stride(1);
    args.length_stride = lengths.stride(0);
    args.splits = decode_splits(q.size(0), args.query_heads, args.kv_heads);
    const int groups = args.query_heads / args.kv_heads <= kMatrix ? args.kv_heads : args.query_heads;
    Tensor partial;
    if (args.splits > 1) {
        partial = torch::empty({q.size(0), args.query_heads, args.splits, kPartialSize},
                               q.options().dtype(torch::kFloat32));
        args.partial = partial.data_ptr<float>();
    }
    const dim3 grid(groups, q.size(0), args.splits);
    const auto stream = current_stream();
    // With enough KV groups to fill the GPU, a shorter tile lowers register pressure.
    const bool narrow_dense = !stats && threshold == 0 && q.size(0) * args.kv_heads >= 256;
    if (narrow_dense) {
        if (args.query_heads / args.kv_heads == kMatrix) {
            hipLaunchKernelGGL((attention_kernel<false, false, kMatrix, true, kMatrix>),
                               grid, dim3(kWave), 0, stream, args);
        } else {
            hipLaunchKernelGGL((attention_kernel<false, false, kMatrix, true>), grid, dim3(kWave), 0, stream, args);
        }
    } else if (!stats && args.query_heads / args.kv_heads == kMatrix) {
        if (threshold == 0) {
            hipLaunchKernelGGL((attention_kernel<false, false, kDecodeTile, true, kMatrix>),
                               grid, dim3(kWave), 0, stream, args);
        } else {
            hipLaunchKernelGGL((attention_kernel<false, false, kDecodeTile, false, kMatrix>),
                               grid, dim3(kWave), 0, stream, args);
        }
    } else if (stats) {
        hipLaunchKernelGGL((attention_kernel<false, true, kDecodeTile>), grid, dim3(kWave), 0, stream, args);
    } else if (threshold == 0) {
        hipLaunchKernelGGL((attention_kernel<false, false, kDecodeTile, true>), grid, dim3(kWave), 0, stream, args);
    } else {
        hipLaunchKernelGGL((attention_kernel<false, false, kDecodeTile>), grid, dim3(kWave), 0, stream, args);
    }
    check_launch();
    if (args.splits > 1) {
        hipLaunchKernelGGL(merge_decode, dim3(args.query_heads, q.size(0)), dim3(kDim), 0, stream, args);
        check_launch();
    }
    return out;
}

Tensor blasst_prefill(const Tensor& q, const Tensor& k, const Tensor& v, double scale,
                      double threshold, c10::optional<Tensor> stats) {
    TORCH_CHECK(q.size(-1) == kDim, "BLASST prefill requires D=128");
    const c10::DeviceGuard guard(q.device());
    Tensor out = torch::empty_like(q);
    Attention args = make_args(q, k, v, out, scale, threshold, stats);
    args.length = q.size(1);
    if (q.size(0) == 0 || args.length == 0) return out;
    args.prefill_log_threshold = threshold > 0 && threshold < args.length
                               ? static_cast<float>(std::log2(threshold / args.length)) : -INFINITY;
    const dim3 grid(args.query_heads, q.size(0), (args.length + kPrefillRows - 1) / kPrefillRows);
    const auto stream = current_stream();
    const int tiles = (args.length + kPrefillTile - 1) / kPrefillTile;
    Tensor packed = torch::empty({2, q.size(0), args.kv_heads, tiles, kDim, kPrefillTile}, q.options());
    args.packed_keys = reinterpret_cast<Word*>(packed.data_ptr<c10::BFloat16>());
    args.packed_values = args.packed_keys + packed.numel() / 2;
    const dim3 pack_grid(tiles, args.kv_heads, q.size(0));
    hipLaunchKernelGGL((pack_prefill<kPrefillTile, false>), pack_grid, dim3(256), 0, stream, args);
    check_launch();
    hipLaunchKernelGGL((pack_prefill<kPrefillTile, true>), pack_grid, dim3(256), 0, stream, args);
    check_launch();
    if (!stats && std::isfinite(args.scale) && args.scale > 0.f && args.prefill_log_threshold == -INFINITY) {
        hipLaunchKernelGGL((attention_kernel<true, false, kPrefillTile, true>), grid,
                           dim3(kPrefillRows / kMatrix * kWave), 0, stream, args);
    } else if (args.query_heads / args.kv_heads > 4 && (stats || args.prefill_log_threshold != -INFINITY)) {
        if (stats) {
            hipLaunchKernelGGL((attention_kernel<true, true, kPrefillTile, false, 0, kMatrix>), grid,
                               dim3(kPrefillRows / kMatrix * kWave), 0, stream, args);
        } else {
            hipLaunchKernelGGL((attention_kernel<true, false, kPrefillTile, false, 0, kMatrix>), grid,
                               dim3(kPrefillRows / kMatrix * kWave), 0, stream, args);
        }
    } else if (stats) {
        hipLaunchKernelGGL((attention_kernel<true, true, kPrefillTile>), grid, dim3(kPrefillRows / kMatrix * kWave), 0, stream, args);
    } else {
        hipLaunchKernelGGL((attention_kernel<true, false, kPrefillTile>), grid, dim3(kPrefillRows / kMatrix * kWave), 0, stream, args);
    }
    check_launch();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode", &blasst_decode, "BLASST decode over paged KV",
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"), py::arg("block_tables"),
          py::arg("seq_lens"), py::arg("scale"), py::arg("threshold_scale_factor"),
          py::arg("stats") = py::none());
    m.def("prefill", &blasst_prefill, "BLASST causal prefill",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("scale"),
          py::arg("threshold_scale_factor"), py::arg("stats") = py::none());
    m.def("config", &blasst_config, "Skip granularity of this implementation",
          py::arg("B"), py::arg("Hq"), py::arg("Hkv"), py::arg("L"));
}
