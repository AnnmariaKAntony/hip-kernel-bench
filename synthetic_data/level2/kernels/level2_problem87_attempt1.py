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
#include <cmath>             // For expf, logf, tanhf

// Helper function for Mish activation
// Mish(x) = x * tanh(softplus(x))
// softplus(x) = log(1 + exp(x))
__device__ inline float mish_activation(float x) {
    return x * tanhf(logf(1.0f + expf(x)));
}

// Fused kernel for element-wise subtraction (twice) followed by Mish activation.
// This kernel takes an input tensor, subtracts two constant values from each element,
// and then applies the Mish activation function element-wise.
__global__ void fused_sub_sub_mish_kernel(
    const float* input,
    float* output,
    int total_elements,
    float subtract_value_1,
    float subtract_value_2) {
    
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // Apply first subtraction
        val = val - subtract_value_1;
        
        // Apply second subtraction
        val = val - subtract_value_2;
        
        // Apply Mish activation
        val = mish_activation(val);
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel for fused operations.
torch::Tensor fused_sub_sub_mish_hip(torch::Tensor input, float subtract_value_1, float subtract_value_2) {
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
    fused_sub_sub_mish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        total_elements,              // Total number of elements to process
        subtract_value_1,            // First value to subtract
        subtract_value_2             // Second value to subtract
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_sub_sub_mish_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_sub_sub_mish_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused double subtraction
    and Mish activation using a custom HIP kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        
        # Store subtraction values to be passed to the fused kernel
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2
        
        # Store the loaded inline extension for use in forward pass
        self.fused_sub_sub_mish = fused_ops

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation (PyTorch's optimized implementation)
        x = self.conv(x)

        # Call the fused HIP kernel for double subtraction and Mish activation
        x = self.fused_sub_sub_mish.fused_sub_sub_mish_hip(x, self.subtract_value_1, self.subtract_value_2)
        
        return x