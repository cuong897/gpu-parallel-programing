import glob
import os

import torch
from setuptools import setup
from torch.utils.cpp_extension import ROCM_HOME, TORCH_LIB_PATH, BuildExtension, CUDAExtension

# Build for ROCm only. Do not depend on torch.cuda.is_available(): the build must
# also work on a node where the GPU is not visible.
if not (torch.version.hip and ROCM_HOME and os.path.exists(ROCM_HOME)):
    raise RuntimeError("This project needs a ROCm build of PyTorch and a ROCm install (ROCM_HOME).")

os.environ["CC"] = f"{ROCM_HOME}/bin/hipcc"
os.environ["CXX"] = f"{ROCM_HOME}/bin/hipcc"
os.environ["TORCH_DONT_CHECK_COMPILER_ABI"] = "1"
ARCH = os.environ.get("BLASST_ARCH", "gfx90a")  # one MI250 GCD

setup(
    name="blasst",
    ext_modules=[
        CUDAExtension(
            "blasst",
            sources=sorted(glob.glob("csrc/*.cpp")),  # every .cpp in csrc/ (headers: #include them)
            library_dirs=[f"{ROCM_HOME}/lib", TORCH_LIB_PATH],
            runtime_library_dirs=[f"{ROCM_HOME}/lib", TORCH_LIB_PATH],
            extra_compile_args=[
                "-O3",
                "-DNDEBUG",
                "-std=c++17",
                f"--offload-arch={ARCH}",
                "-D__HIP_PLATFORM_AMD__=1",
                "-DUSE_ROCM",
            ],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
