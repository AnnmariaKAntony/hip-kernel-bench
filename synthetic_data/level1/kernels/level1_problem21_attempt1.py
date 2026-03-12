import torch
import torch.nn as nn
import os
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# C++ source code for the custom sigmoid kernel
sigmoid_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

// HIP kernel for element-wise sigmoid
__global__ void sigmoid_kernel(const float* x_ptr, float* out_ptr, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out_ptr[idx] = 1.0f / (1.0f + expf(-x_ptr[idx]));
    }
}

// C++ wrapper function to be called from Python
torch::Tensor sigmoid_hip_forward(torch::Tensor x) {
    // Ensure input is on CUDA/HIP device, is contiguous, and is float32
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA/HIP device!");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous!");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32 (torch.float)!");

    // Get the total number of elements
    auto size = x.numel();

    // Allocate output tensor on the same device as input, with the same shape and dtype
    auto out = torch::empty_like(x);

    // Get raw pointers to the tensor data
    const float* x_data_ptr = x.data_ptr<float>();
    float* out_data_ptr = out.data_ptr<float>();

    // Define block and grid dimensions for kernel launch
    // A common block size is 256 or 1024. 256 is generally a safe choice.
    const int block_size = 256; 
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    sigmoid_kernel<<<num_blocks, block_size>>>(
        x_data_ptr,
        out_data_ptr,
        size
    );

    // Optional: Check for kernel launch errors (uncomment for debugging)
    // HIP_CHECK(hipGetLastError()); 
    // Optional: Synchronize device (uncomment if immediate synchronization is needed, e.g., for precise timing)
    // hipDeviceSynchronize(); 

    return out;
}
"""

# Load the HIP kernel and its C++ wrapper into a PyTorch extension
sigmoid_hip_extension = load_inline(
    name="sigmoid_hip_extension",
    cpp_sources=sigmoid_cpp_source,
    functions=["sigmoid_hip_forward"],
    verbose=False, # Set to True for more compilation output
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a Sigmoid activation using a custom HIP kernel.
    """
    def __init__(self):
        super().__init__()
        # Store the loaded HIP function from the extension
        self.sigmoid_op = sigmoid_hip_extension.sigmoid_hip_forward
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Sigmoid activation to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of any shape. Expected to be on a GPU 
                              (CUDA/HIP device) and of float32 dtype.

        Returns:
            torch.Tensor: Output tensor with Sigmoid applied, same shape as input.
        """
        return self.sigmoid_op(x)

batch_size = 4096
dim = 393216

def get_inputs():
    # Ensure inputs are moved to the GPU for the HIP kernel to execute correctly
    x = torch.rand(batch_size, dim).cuda()
    return [x]

def get_init_inputs():
    return [] # No special initialization inputs needed