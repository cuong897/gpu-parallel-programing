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
constexpr int kWave = 64;
constexpr int kMatrix = 16;
constexpr int kTile = 64;
constexpr int kPrefillTile = 32;
constexpr int kDecodeSmallTile = 16;
constexpr int kDecodeLargeTile = 32;
constexpr int kPrefillRows = 128;
constexpr int kVoteRows = 32;
constexpr int kPartialSize = kDim + 2;
// Padding shifts adjacent token rows across LDS banks during P * V.
constexpr int kLdsStride = kDim + 8;

int decode_tile(int query_heads, int kv_heads) {
    return query_heads / kv_heads > 4 ? kDecodeSmallTile : kDecodeLargeTile;
}

int decode_splits(int batch, int kv_heads, int length, int tile) {
    if (batch == 0 || kv_heads == 0) return 1;
    const int tiles = ((length + kTile - 1) / kTile) * (kTile / tile);
    const int split_budget = tile == kDecodeLargeTile ? 4096 : 1664;
    return std::max(1, std::min((split_budget + batch * kv_heads - 1) / (batch * kv_heads),
                               std::min(64, tiles / 8)));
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

__device__ Word to_bf16(float x) {
    unsigned bits = __float_as_uint(x);
    return static_cast<Word>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ Packed load4(const Word* base, int64_t stride) {
    Packed packed;
    if (stride == 1) {
        __builtin_memcpy(&packed, base, sizeof(packed));
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) packed[i] = static_cast<short>(base[i * stride]);
    }
    return packed;
}

template<int Threads, int Tile>
__device__ __forceinline__ void stage_kv(Word* tile, const Word* input, Layout strides,
                         int page, int first, int head, int count) {
    constexpr int copy_width = 8;
    constexpr int chunks_per_row = kDim / copy_width;
    static_assert(Tile * chunks_per_row % Threads == 0);
    const auto base = strides.offset(page, first, head);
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

__device__ float row_max(float x) {
    #pragma unroll
    for (int shift = 8; shift != 0; shift /= 2) x = fmaxf(x, __shfl_xor(x, shift, 16));
    return x;
}

__device__ float row_sum(float x) {
    #pragma unroll
    for (int shift = 8; shift != 0; shift /= 2) x += __shfl_xor(x, shift, 16);
    return x;
}

__device__ Fragment mfma(Packed a, Packed b, Fragment c) {
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
}

// One wave handles up to 16 rows. Prefill pairs two waves for its shared vote.
template<bool Causal, bool Count, int Tile>
__global__ void attention_kernel(Attention args) {
    constexpr int tile_size = Tile;
    constexpr int waves = Causal ? kPrefillRows / kMatrix : 1;
    alignas(16) __shared__ Word kv_tile[tile_size][kLdsStride];
    alignas(8) __shared__ Word weights[waves][kMatrix][tile_size + 8];
    __shared__ int wave_keep[waves];
    const int wave = threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    const int vote_wave_first = wave / 2 * 2;
    const bool count_owner = lane == 0 && (!Causal || wave == vote_wave_first);
    const int col = lane % kMatrix;
    const int row_first = (lane / kMatrix) * 4;
    const int b = blockIdx.y;
    const int group_size = args.query_heads / args.kv_heads;
    const int group_rows = group_size <= kMatrix ? group_size : 1;
    const int q_head = Causal ? blockIdx.x : blockIdx.x * group_rows;
    const int kv_head = q_head / group_size;
    const int length = Causal ? args.length : args.lengths[b * args.length_stride];
    const int query_block = static_cast<int>(blockIdx.z);
    const int q_first = Causal ? query_block * kPrefillRows + wave * kMatrix : 0;
    const int q_count = Causal ? max(0, min(kMatrix, length - q_first)) : group_rows;
    const int split = Causal ? 0 : query_block;
    const int tile_count = (length + tile_size - 1) / tile_size;
    const int tiles_per_split = (tile_count + args.splits - 1) / args.splits;
    const int tile_first = split * tiles_per_split;
    const int tile_end = Causal ? min(tile_count, (query_block * kPrefillRows +
                        kPrefillRows + tile_size - 1) / tile_size)
                       : min(tile_count, tile_first + tiles_per_split);
    float threshold = args.prefill_log_threshold;
    if constexpr (!Causal) {
        threshold = args.threshold > 0 && args.threshold < length
                  ? static_cast<float>(log(args.threshold / length)) : -INFINITY;
    }
    // The seed tile only supplies a maximum for voting in later decode splits.
    const bool seed = !Causal && split > 0 && tile_first < tile_end && threshold != -INFINITY;

    Packed query[kDim / kMatrix] = {};
    if (col < q_count) {
        const Word* q_row = args.q + args.q_layout.offset(
            b, Causal ? q_first + col : 0, Causal ? q_head : q_head + col);
        #pragma unroll
        for (int d = 0; d < kDim / kMatrix; ++d)
            query[d] = load4(q_row + (d * kMatrix + row_first) * args.q_layout.dim,
                             args.q_layout.dim);
    }

    Fragment seen = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    Fragment maximum = seen;
    Fragment denominator = {};
    Fragment output[kDim / kMatrix] = {};
    unsigned skipped = 0;
    unsigned total = 0;

    for (int loop = tile_first - int(seed); loop < tile_end; ++loop) {
        const bool seed_only = loop < tile_first;
        const int tile = seed_only ? 0 : loop;
        const int token_first = tile * tile_size;
        const int key_count = min(tile_size, length - token_first);
        const int page = Causal ? b
            : args.pages[b * args.page_batch + (token_first / kTile) * args.page_token];
        const int key_start = Causal ? token_first : token_first % kTile;
        stage_kv<waves * kWave, tile_size>(&kv_tile[0][0], args.k, args.k_layout, page, key_start, kv_head, key_count);
        __syncthreads();
        Fragment score[tile_size / kMatrix] = {};
        #pragma unroll
        for (int key_block = 0; key_block < tile_size / kMatrix; ++key_block) {
            const Word* key_row = kv_tile[key_block * kMatrix + col];
            #pragma unroll
            for (int d = 0; d < kDim / kMatrix; ++d) {
                const Packed key_fragment = load4(key_row + d * kMatrix + row_first, 1);
                score[key_block] = mfma(query[d], key_fragment, score[key_block]);
            }
        }

        Fragment tile_max;
        bool keep = false;
        #pragma unroll
        for (int row = 0; row < 4; ++row) {
            const int query_row = row_first + row;
            float best = -INFINITY;
            #pragma unroll
            for (int key_block = 0; key_block < tile_size / kMatrix; ++key_block) {
                const int key = key_block * kMatrix + col;
                float x = -INFINITY;
                if (query_row < q_count && key < key_count &&
                    (!Causal || token_first + key <= q_first + query_row)) {
                    x = score[key_block][row] * args.scale;
                }
                score[key_block][row] = x;
                best = fmaxf(best, x);
            }
            tile_max[row] = row_max(best);
            seen[row] = fmaxf(seen[row], tile_max[row]);
            keep |= tile_max[row] != -INFINITY &&
                    (threshold == -INFINITY || tile_max[row] - seen[row] >= threshold);
        }
        if (seed_only) {
            __syncthreads();
            continue;
        }

        const int valid_rows = Causal ? max(0, q_count - max(0, token_first - q_first)) : q_count;
        bool keep_group = true;
        bool keep_any = true;
        if (threshold != -INFINITY) {
            const int keep_wave = __any(keep);
            if constexpr (Causal) {
                if (lane == 0) wave_keep[wave] = keep_wave;
                __syncthreads();
                keep_group = wave_keep[vote_wave_first] || wave_keep[vote_wave_first + 1];
                keep_any = false;
                #pragma unroll
                for (int w = 0; w < waves; ++w) keep_any |= wave_keep[w] != 0;
            } else {
                keep_group = keep_wave;
                keep_any = keep_group;
            }
        }
        if constexpr (Count) {
            if (count_owner) {
                const int rows = Causal ? max(0, min(kVoteRows, length - q_first)
                                                  - max(0, token_first - q_first))
                                        : q_count;
                total += rows;
                if (!keep_group) skipped += rows;
            }
        }
        if (!keep_any) {
            __syncthreads();
            continue;
        }

        if (keep_group) {
            #pragma unroll
            for (int row = 0; row < 4; ++row) {
                const float next = fmaxf(maximum[row], tile_max[row]);
                const float alpha = denominator[row] == 0.f ? 0.f : __expf(maximum[row] - next);
                float sum = 0.f;
                #pragma unroll
                for (int key_block = 0; key_block < tile_size / kMatrix; ++key_block) {
                    const float x = score[key_block][row];
                    const float p = x != -INFINITY ? __expf(x - next) : 0.f;
                    sum += p;
                    weights[wave][row_first + row][key_block * kMatrix + col] = to_bf16(p);
                }
                denominator[row] = denominator[row] * alpha + row_sum(sum);
                maximum[row] = next;
                #pragma unroll
                for (int d = 0; d < kDim / kMatrix; ++d) output[d][row] *= alpha;
            }
        }
        __syncthreads();

        stage_kv<waves * kWave, tile_size>(&kv_tile[0][0], args.v, args.v_layout, page, key_start, kv_head, key_count);
        __syncthreads();
        if (keep_group && valid_rows > 0) {
            #pragma unroll
            for (int key_block = 0; key_block < tile_size / kMatrix; ++key_block) {
                const int key_first = key_block * kMatrix + row_first;
                const Packed probability = load4(&weights[wave][col][key_first], 1);
                #pragma unroll
                for (int d = 0; d < kDim / kMatrix; ++d) {
                    Packed values;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        values[j] = static_cast<short>(kv_tile[key_first + j][d * kMatrix + col]);
                    output[d] = mfma(probability, values, output[d]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        const int query_row = row_first + row;
        if (query_row >= q_count) break;
        const int h = Causal ? q_head : q_head + query_row;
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
    __shared__ float factors[64];
    __shared__ float reciprocal;
    if (d == 0) {
        float maximum = -INFINITY;
        for (int s = 0; s < args.splits; ++s) maximum = fmaxf(maximum, row[s * kPartialSize + kDim]);
        float denominator = 0;
        for (int s = 0; s < args.splits; ++s) {
            const float* split = row + s * kPartialSize;
            factors[s] = split[kDim + 1] > 0 ? __expf(split[kDim] - maximum) : 0.f;
            denominator += factors[s] * split[kDim + 1];
        }
        reciprocal = denominator > 0 ? 1.f / denominator : 0.f;
    }
    __syncthreads();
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
    args.scale = scale;
    args.threshold = threshold;
    args.splits = 1;
    if (stats) {
        args.stats = reinterpret_cast<unsigned long long*>(stats->data_ptr<int64_t>());
        args.stats_stride = stats->stride(0);
    }
    return args;
}
} // namespace

py::dict blasst_config(int64_t batch, int64_t query_heads, int64_t kv_heads, int64_t length) {
    py::dict decode, prefill, config;
    const int tile = decode_tile(query_heads, kv_heads);
    const int splits = decode_splits(batch, kv_heads, length, tile);
    decode["Bc"] = tile;
    decode["group_heads"] = query_heads / kv_heads <= kMatrix;
    decode["num_splits"] = splits;
    decode["seed_first_tile"] = splits > 1;
    prefill["Br"] = kPrefillRows;
    prefill["Bc"] = kPrefillTile;
    prefill["vote_rows"] = kVoteRows;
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
    const int tile = decode_tile(args.query_heads, args.kv_heads);
    args.splits = decode_splits(q.size(0), args.kv_heads, pages.size(1) * kTile, tile);
    const int groups = args.query_heads / args.kv_heads <= kMatrix ? args.kv_heads : args.query_heads;
    Tensor partial;
    if (args.splits > 1) {
        partial = torch::empty({q.size(0), args.query_heads, args.splits, kPartialSize},
                               q.options().dtype(torch::kFloat32));
        args.partial = partial.data_ptr<float>();
    }
    const dim3 grid(groups, q.size(0), args.splits);
    const auto stream = current_stream();
    if (tile == kDecodeSmallTile) {
        if (stats) {
            hipLaunchKernelGGL((attention_kernel<false, true, kDecodeSmallTile>), grid, dim3(kWave), 0, stream, args);
        } else {
            hipLaunchKernelGGL((attention_kernel<false, false, kDecodeSmallTile>), grid, dim3(kWave), 0, stream, args);
        }
    } else {
        if (stats) {
            hipLaunchKernelGGL((attention_kernel<false, true, kDecodeLargeTile>), grid, dim3(kWave), 0, stream, args);
        } else {
            hipLaunchKernelGGL((attention_kernel<false, false, kDecodeLargeTile>), grid, dim3(kWave), 0, stream, args);
        }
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
                               ? static_cast<float>(std::log(threshold / args.length)) : -INFINITY;
    const dim3 grid(args.query_heads, q.size(0), (args.length + kPrefillRows - 1) / kPrefillRows);
    const auto stream = current_stream();
    if (stats) {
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
