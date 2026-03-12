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
#include <cmath>             // For tanhf

// Fused kernel for element-wise subtraction, Tanh activation, and another element-wise subtraction.
// This kernel takes an input tensor, subtracts a first constant value from each element,
// applies the Tanh activation function, and then subtracts a second constant value.
// All operations are performed element-wise.
__global__ void fused_sub_tanh_sub_kernel(
    const float* input,
    float* output,
    int total_elements,
    float subtract1_value,
    float subtract2_value) {
    
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // Operation 1: Subtract the first value
        val = val - subtract1_value;
        
        // Operation 2: Apply Tanh activation
        val = tanhf(val);
        
        // Operation 3: Subtract the second value
        val = val - subtract2_value;
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel for fused operations.
torch::Tensor fused_sub_tanh_sub_hip(torch::Tensor input, float subtract1_value, float subtract2_value) {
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
    fused_sub_tanh_sub_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        total_elements,              // Total number of elements to process
        subtract1_value,             // First value to subtract
        subtract2_value              // Second value to subtract
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_sub_tanh_sub_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_sub_tanh_sub_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused subtraction-tanh-subtraction
    using a custom HIP kernel, followed by average pooling.
    """
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        
        # Store subtraction values to be passed to the fused kernel
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        
        # Initialize the average pooling layer and move it to the GPU
        self.avgpool = nn.AvgPool2d(kernel_size_pool).cuda()
        
        # Store the loaded inline extension for use in forward pass
        self.fused_sub_tanh_sub = fused_ops

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation (PyTorch's optimized implementation)
        x = self.conv(x)

        # Call the fused HIP kernel for subtraction, Tanh, and another subtraction
        x = self.fused_sub_tanh_sub.fused_sub_tanh_sub_hip(x, self.subtract1_value, self.subtract2_value)
        
        # Perform average pooling operation (PyTorch's optimized implementation)
        x = self.avgpool(x)
        
        return x