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
#include <cmath>             // For fmaxf, fminf

// Helper function for ReLU6 activation
// ReLU6(x) = min(max(0, x), 6)
__device__ inline float relu6_activation(float x) {
    return fminf(fmaxf(0.0f, x), 6.0f);
}

// Helper function for Hardswish activation
// Hardswish(x) = x * ReLU6(x + 3) / 6
__device__ inline float hardswish_activation(float x) {
    return x * relu6_activation(x + 3.0f) / 6.0f;
}

// Fused kernel for element-wise subtraction followed by Hardswish activation.
// This kernel takes an input tensor, subtracts a constant value from each element,
// and then applies the Hardswish activation function element-wise.
__global__ void fused_sub_hardswish_kernel(const float* input, float* output, int total_elements, float subtract_value) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // Apply subtraction
        val = val - subtract_value;
        
        // Apply Hardswish activation
        val = hardswish_activation(val);
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel for fused subtraction and Hardswish.
torch::Tensor fused_sub_hardswish_hip(torch::Tensor input, float subtract_value) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    int total_elements = input.numel();
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_sub_hardswish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        total_elements,              // Total number of elements to process
        subtract_value               // Value to subtract
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_sub_hardswish_ops = load_inline(
    name="fused_sub_hardswish_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_sub_hardswish_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused subtraction and HardSwish activation
    using a custom HIP kernel, followed by MaxPool and Mish activation functions.
    """
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        self.subtract_value = subtract_value
        # Initialize the max pooling layer and move it to the GPU
        self.pool = nn.MaxPool2d(pool_kernel_size).cuda()
        
        # Store the loaded inline extension for use in forward pass
        self.fused_sub_hardswish = fused_sub_hardswish_ops

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for subtraction and Hardswish activation
        x = self.fused_sub_hardswish.fused_sub_hardswish_hip(x, self.subtract_value)
        
        # Perform max pooling operation (PyTorch's optimized implementation)
        x = self.pool(x)
        
        # Apply Mish activation function (PyTorch's optimized implementation)
        x = F.mish(x)
        
        return x