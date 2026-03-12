import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code
hip_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs
#include <cmath>             // For fmaxf, fminf (though not strictly needed for basic leaky_relu)

// Fused kernel for element-wise division by a constant,
// followed by LeakyReLU activation.
__global__ void fused_divide_leakyrelu_kernel(const float* input, float* output,
                                             float divisor, float negative_slope,
                                             int total_elements) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        // 1. Element-wise division
        float val = input[idx] / divisor;

        // 2. LeakyReLU: val if val > 0 else val * negative_slope
        output[idx] = (val > 0) ? val : val * negative_slope;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_divide_leakyrelu_hip(torch::Tensor input, float divisor, float negative_slope) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    int total_elements = input.numel();
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_divide_leakyrelu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        divisor,                     // Constant to divide by
        negative_slope,              // Negative slope for LeakyReLU
        total_elements               // Total number of elements to process
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_divide_leakyrelu_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_divide_leakyrelu_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused division by a constant
    and LeakyReLU activation using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Store the division constant
        self.divisor = divisor
        # Store the negative slope for LeakyReLU (default is 0.01 in PyTorch's F.leaky_relu)
        self.leaky_relu_negative_slope = 0.01 
        
        # Store a reference to the fused HIP operation
        self.fused_divide_leakyrelu_op = fused_ops.fused_divide_leakyrelu_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)
        
        # Call the fused HIP kernel for division and LeakyReLU activation
        x = self.fused_divide_leakyrelu_op(x, self.divisor, self.leaky_relu_negative_slope)
        
        return x