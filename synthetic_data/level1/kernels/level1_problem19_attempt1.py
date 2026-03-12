import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

relu_hip_cpp_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include HIP runtime

// Element-wise ReLU kernel
__global__ void relu_kernel(const float* in, float* out, int size) {
    // CRITICAL RULE 3: Use <<<blocks, threads>>> launch syntax
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = (in[idx] > 0.0f) ? in[idx] : 0.0f;
    }
}

torch::Tensor relu_hip_forward(torch::Tensor x) {
    // Ensure the input tensor is on the GPU
    if (!x.is_cuda()) {
        x = x.cuda();
    }

    // Get the total number of elements
    auto size = x.numel();
    
    // Create an output tensor on the GPU with the same shape and type as input
    auto out = torch::empty_like(x);

    // Define kernel launch parameters
    const int block_size = 256; // Standard block size
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    relu_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), // Input data pointer
        out.data_ptr<float>(), // Output data pointer
        size // Total number of elements
    );

    return out;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
relu_custom_extension = load_inline(
    name="relu_hip_extension",
    cpp_sources=relu_hip_cpp_source,
    functions=["relu_hip_forward"],
    verbose=False, # Set to True for verbose compilation output
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs ReLU activation using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self.relu_hip_func = relu_custom_extension.relu_hip_forward
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies ReLU activation to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with ReLU applied, same shape as input.
        """
        return self.relu_hip_func(x)

# The following functions are provided for testing purposes and should not be part of the final output.
# batch_size = 4096
# dim = 393216

# def get_inputs():
#     x = torch.rand(batch_size, dim).cuda() # Ensure inputs are on GPU for the HIP kernel
#     return [x]

# def get_init_inputs():
#     return []