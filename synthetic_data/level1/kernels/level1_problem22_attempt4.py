import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# HIP kernel and C++ wrapper for element-wise Tanh
tanh_hip_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf
#include <torch/extension.h> // For torch::Tensor and TORCH_CHECK

// HIP kernel for element-wise Tanh
__global__ void tanh_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = tanhf(x[idx]); // Use tanhf for float
    }
}

// C++ wrapper function to be called from PyTorch
torch::Tensor tanh_hip(torch::Tensor x) {
    // Ensure input is on a CUDA-compatible device (which includes HIP/ROCm)
    // and is contiguous. PyTorch maps 'cuda' to AMD GPUs when ROCm is active.
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on a CUDA-compatible device (e.g., HIP/ROCm GPU).");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous.");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be of float32 type.");

    // Get tensor properties
    auto size = x.numel();
    // Create output tensor on the same device as input
    auto out = torch::empty_like(x);

    // Calculate launch configuration
    const int block_size = 256; // A common block size
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the kernel
    tanh_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        size
    );

    // Synchronize and check for HIP errors
    // While hipGetLastError() is good for debugging, for production code
    // it's often omitted for performance, relying on subsequent API calls
    // to report errors or explicit hipDeviceSynchronize() if needed.
    // For this example, keeping it for robustness.
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        // Handle error by throwing a PyTorch exception
        TORCH_CHECK(false, "HIP kernel launch failed: ", hipGetErrorString(err));
    }

    return out;
}
"""

# Load the custom HIP extension
# FIX: 'extra_hip_cflags' is not a valid argument for load_inline.
# For C++ sources compiled with hipcc (when CXX env var is set),
# use 'extra_cflags' to pass compiler flags.
tanh_extension = load_inline(
    name="tanh_extension",
    cpp_sources=tanh_hip_source,
    functions=["tanh_hip"],
    verbose=True,
    extra_cflags=["-std=c++17"], # Corrected argument name
)

class Model(nn.Module):
    """
    Simple model that performs a Tanh activation.
    """
    def __init__(self):
        super(Model, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Tanh activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with Tanh applied, same shape as input.
        """
        return torch.tanh(x)


class ModelNew(nn.Module):
    """
    Optimized model that performs a Tanh activation using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Load the custom HIP function from the extension
        self.custom_tanh_op = tanh_extension.tanh_hip
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies custom HIP Tanh activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with Tanh applied, same shape as input.
        """
        return self.custom_tanh_op(x)

batch_size = 4096
dim = 393216

def get_inputs():
    x = torch.rand(batch_size, dim)
    # FIX: The input tensor needs to be explicitly moved to the HIP device
    # (which PyTorch refers to as 'cuda' when ROCm is active).
    if torch.cuda.is_available():
        x = x.to("cuda")
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed