import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# --- HIP Kernel for ReLU Activation ---
hip_relu_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs
#include <cmath>             // For fmaxf

// Element-wise ReLU activation kernel
// ReLU(x) = max(0, x)
__global__ void relu_kernel(const float* input_ptr, float* output_ptr, long long total_elements) {
    // Calculate the global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        output_ptr[idx] = fmaxf(0.0f, input_ptr[idx]);
    }
}

// PyTorch wrapper function that launches the HIP ReLU kernel
torch::Tensor fused_relu_hip(torch::Tensor input) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    long long total_elements = input.numel();
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    hipLaunchKernelGGL(relu_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input.data_ptr<float>(), // Pointer to input data
                       output.data_ptr<float>(),       // Pointer to output data
                       total_elements                  // Total number of elements
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_relu_ops = load_inline(
    name="fused_relu_extension",
    cpp_sources=hip_relu_kernel_source,
    functions=["fused_relu_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a transposed 3D convolution, applies a custom HIP ReLU,
    and then applies group normalization.
    """
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias).cuda()
        # Initialize the group normalization layer and move it to the GPU
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels).cuda()
        
        # Store a reference to the fused HIP ReLU operation
        self.fused_relu_op = fused_relu_ops.fused_relu_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Apply the fused HIP ReLU activation
        x = self.fused_relu_op(x)
        
        # Apply group normalization
        x = self.group_norm(x)
        
        return x