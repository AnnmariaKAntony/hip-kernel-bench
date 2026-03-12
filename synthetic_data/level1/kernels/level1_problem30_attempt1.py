import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

softsign_cpp_source = """
#include <hip/hip_runtime.h>
#include <math.h> // For fabsf

// HIP kernel for element-wise Softsign activation: x / (1 + |x|)
__global__ void softsign_kernel(const float* x_data, float* out_data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out_data[idx] = x_data[idx] / (1.0f + fabsf(x_data[idx]));
    }
}

// C++ wrapper function to launch the HIP kernel
torch::Tensor softsign_hip(torch::Tensor x) {
    // Ensure input is float and on HIP device
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on HIP device.");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous.");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32.");

    auto output = torch::empty_like(x);
    int size = x.numel();

    // Define block and grid dimensions
    // A common block size for element-wise kernels is 256
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    softsign_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        size
    );

    return output;
}
"""

# Load the HIP kernel and C++ wrapper
softsign_module = load_inline(
    name="softsign_hip_extension",
    cpp_sources=softsign_cpp_source,
    functions=["softsign_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a Softsign activation using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Store the loaded custom operation
        self.softsign_op = softsign_module.softsign_hip
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Softsign activation to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with Softsign applied, same shape as input.
        """
        return self.softsign_op(x)

batch_size = 4096
dim = 393216

def get_inputs():
    x = torch.rand(batch_size, dim).cuda() # Ensure input is on GPU
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed