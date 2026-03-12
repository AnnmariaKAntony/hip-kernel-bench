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

// Helper function to apply HardSwish and then ReLU
// HardSwish(x) = x * clamp((x + 3) / 6, 0, 1)
// ReLU(y) = max(0, y)
// So, the fused operation is ReLU(HardSwish(x))
__device__ inline float hardswish_then_relu_activation(float x_in) {
    // Calculate HardSwish(x_in)
    float clamped_val = fmaxf(0.0f, fminf(1.0f, (x_in + 3.0f) / 6.0f));
    float hardswish_out = x_in * clamped_val;
    
    // Apply ReLU to the HardSwish output
    return fmaxf(0.0f, hardswish_out);
}

// Fused kernel for HardSwish followed by ReLU activation.
// This kernel takes an input tensor, applies HardSwish to each element,
// and then applies the ReLU activation function element-wise to the HardSwish output.
__global__ void fused_hardswish_relu_kernel(const float* input, float* output, int total_elements) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        // Apply the fused activation function
        output[idx] = hardswish_then_relu_activation(input[idx]);
    }
}

// PyTorch wrapper function that launches the HIP kernel for fused HardSwish and ReLU.
torch::Tensor fused_hardswish_relu_hip(torch::Tensor input) {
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
    fused_hardswish_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        total_elements               // Total number of elements to process
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_hardswish_relu_ops = load_inline(
    name="fused_hardswish_relu_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_hardswish_relu_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused HardSwish and ReLU activation
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        
        # Store the loaded inline extension for use in forward pass
        self.fused_activations = fused_hardswish_relu_ops

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for HardSwish and ReLU activation
        x = self.fused_activations.fused_hardswish_relu_hip(x)
        
        return x