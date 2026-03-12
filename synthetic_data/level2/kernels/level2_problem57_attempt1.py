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

// Helper function to apply ReLU and then the HardSwish formula
// HardSwish(x) is typically x * ReLU6(x + 3) / 6
// where ReLU6(y) = min(max(0, y), 6)
// So, ReLU6(x+3)/6 = min(max(0, (x+3)/6), 1) which is torch.clamp((x+3)/6, 0, 1)
// The original PyTorch sequence is ReLU(input) then HardSwish(ReLU_output).
__device__ inline float relu_then_hardswish_activation(float x_in) {
    // Apply ReLU first
    float relu_out = fmaxf(0.0f, x_in);
    
    // Apply the HardSwish formula to the ReLU output: relu_out * clamp((relu_out + 3) / 6, 0, 1)
    float clamped_val = fmaxf(0.0f, fminf(1.0f, (relu_out + 3.0f) / 6.0f));
    
    return relu_out * clamped_val;
}

// Fused kernel for ReLU followed by HardSwish activation.
// This kernel takes an input tensor, applies ReLU to each element,
// and then applies the HardSwish activation function element-wise to the ReLU output.
__global__ void fused_relu_hardswish_kernel(const float* input, float* output, int total_elements) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        // Apply the fused activation function
        output[idx] = relu_then_hardswish_activation(input[idx]);
    }
}

// PyTorch wrapper function that launches the HIP kernel for fused ReLU and HardSwish.
torch::Tensor fused_relu_hardswish_hip(torch::Tensor input) {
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
    fused_relu_hardswish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        total_elements               // Total number of elements to process
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_relu_hardswish_ops = load_inline(
    name="fused_relu_hardswish_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_relu_hardswish_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused ReLU and HardSwish activation
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        
        # Store the loaded inline extension for use in forward pass
        self.fused_activations = fused_relu_hardswish_ops

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for ReLU and HardSwish activation
        x = self.fused_activations.fused_relu_hardswish_hip(x)
        
        return x