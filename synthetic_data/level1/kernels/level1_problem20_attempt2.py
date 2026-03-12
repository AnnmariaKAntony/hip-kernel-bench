import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

leaky_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs

// LeakyReLU kernel
__global__ void leaky_relu_kernel(const float* in, float* out, float negative_slope, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = in[idx];
        out[idx] = (val >= 0.0f) ? val : val * negative_slope;
    }
}

// Wrapper function to be called from PyTorch
torch::Tensor leaky_relu_hip(torch::Tensor x, float negative_slope) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on a HIP device.");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous.");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be of float32 type.");

    auto out = torch::empty_like(x); // Allocate output tensor on the same device as x
    auto size = x.numel();          // Total number of elements

    const int block_size = 256; // Standard block size, can be tuned
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the kernel
    leaky_relu_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        negative_slope,
        size
    );

    // FIX: The previous attempt used HIP_CHECK(), which is not a standard HIP macro
    // and would lead to a compilation error if not defined elsewhere.
    // We replace it with a direct check using hipGetLastError() and TORCH_CHECK(),
    // which is provided by torch/extension.h.
    hipError_t err = hipGetLastError(); 
    TORCH_CHECK(err == hipSuccess, "HIP kernel launch failed: ", hipGetErrorString(err)); 

    return out;
}
"""

# Load the custom HIP kernel
leaky_relu_hip_module = load_inline(
    name="leaky_relu_hip_extension",
    cpp_sources=leaky_relu_cpp_source,
    functions=["leaky_relu_hip"],
    verbose=True,
    # extra_cuda_cflags is generally processed correctly by hipcc when CXX is set to hipcc.
    # The primary fix was the undefined HIP_CHECK macro.
    extra_cuda_cflags=["-O3"] 
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a LeakyReLU activation using a custom HIP kernel.
    """
    def __init__(self, negative_slope: float = 0.01):
        """
        Initializes the LeakyReLU module.

        Args:
            negative_slope (float, optional): The negative slope of the activation function. Defaults to 0.01.
        """
        super(ModelNew, self).__init__()
        self.negative_slope = negative_slope
        self.leaky_relu_hip_func = leaky_relu_hip_module.leaky_relu_hip
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies custom HIP LeakyReLU activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with LeakyReLU applied, same shape as input.
        """
        # Ensure the input tensor is on GPU before calling the HIP kernel
        if not x.is_cuda:
            x = x.to("cuda")
        
        return self.leaky_relu_hip_func(x, self.negative_slope)

batch_size = 4096
dim = 393216

def get_inputs():
    # Make sure inputs are on GPU for the custom kernel
    x = torch.rand(batch_size, dim).cuda()
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed