import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# --- HIP Kernel for Swish Activation (x * sigmoid(x)) ---
hip_swish_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs
#include <cmath>             // For expf

// Element-wise Swish activation kernel
// Swish(x) = x * sigmoid(x) = x * (1 / (1 + exp(-x)))
__global__ void swish_kernel(const float* input_ptr, float* output_ptr, long long total_elements) {
    // Calculate the global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float x = input_ptr[idx];
        // Calculate sigmoid(x)
        float sigmoid_x = 1.0f / (1.0f + expf(-x));
        // Calculate Swish(x)
        output_ptr[idx] = x * sigmoid_x;
    }
}

// PyTorch wrapper function that launches the HIP Swish kernel
torch::Tensor fused_swish_hip(torch::Tensor input) {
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
    hipLaunchKernelGGL(swish_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input.data_ptr<float>(), // Pointer to input data
                       output.data_ptr<float>(),       // Pointer to output data
                       total_elements                  // Total number of elements
    );

    return output;
}
"""

# --- HIP Kernel for HardSwish Activation ---
hip_hardswish_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs
#include <cmath>             // For fmaxf, fminf

// Element-wise HardSwish activation kernel
// HardSwish(x) = x * min(max(x + 3, 0), 6) / 6
__global__ void hardswish_kernel(const float* input_ptr, float* output_ptr, long long total_elements) {
    // Calculate the global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float x = input_ptr[idx];
        // HardSwish(x) = x * torch.clamp(x + 3, 0, 6) / 6
        float y_plus_3 = x + 3.0f;
        // Equivalent to torch.clamp(y_plus_3, 0, 6)
        float relu6_val = fmaxf(0.0f, fminf(6.0f, y_plus_3));
        output_ptr[idx] = x * relu6_val / 6.0f;
    }
}

// PyTorch wrapper function that launches the HIP HardSwish kernel
torch::Tensor fused_hardswish_hip(torch::Tensor input) {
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
    hipLaunchKernelGGL(hardswish_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input.data_ptr<float>(), // Pointer to input data
                       output.data_ptr<float>(),       // Pointer to output data
                       total_elements                  // Total number of elements
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_swish_ops = load_inline(
    name="fused_swish_extension",
    cpp_sources=hip_swish_kernel_source,
    functions=["fused_swish_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

fused_hardswish_ops = load_inline(
    name="fused_hardswish_extension",
    cpp_sources=hip_hardswish_kernel_source,
    functions=["fused_hardswish_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, applies a custom HIP Swish activation,
    group normalization, and then a custom HIP HardSwish activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias).cuda()
        # Initialize the group normalization layer and move it to the GPU
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels, eps=eps).cuda()

        # Store references to the fused HIP operations
        self.swish_op = fused_swish_ops.fused_swish_hip
        self.hardswish_op = fused_hardswish_ops.fused_hardswish_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda() # FIX: Completed the line to move the input tensor to CUDA
        x = self.conv_transpose(x)
        x = self.swish_op(x)  # Use custom HIP Swish activation
        x = self.group_norm(x)
        x = self.hardswish_op(x)  # Use custom HIP HardSwish activation
        return x