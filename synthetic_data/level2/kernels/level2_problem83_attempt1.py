import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code for fused minimum and clamp operations
hip_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs
#include <cmath>             // For fminf, fmaxf

// Fused kernel for performing the operations:
// 1. x = torch.min(x, min_value_param)
// 2. x = torch.clamp(x, min=min_value_param, max=max_value_param)
// This is an element-wise operation.
__global__ void fused_min_clamp_kernel(const float* input, float* output,
                                       float min_value_param, float max_value_param,
                                       long long total_elements) {
    // Calculate the global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];

        // First operation: x = torch.min(x, min_value_param)
        // This ensures val_after_min <= min_value_param
        float val_after_min = fminf(val, min_value_param);

        // Second operation: x = torch.clamp(val_after_min, min=min_value_param, max=max_value_param)
        // Since val_after_min is already <= min_value_param, and we are clamping with min=min_value_param,
        // the result will be min_value_param if val_after_min < min_value_param,
        // and val_after_min if val_after_min == min_value_param.
        // Also, since min_value_param <= max_value_param (a reasonable assumption for clamp),
        // fminf(val_after_min, max_value_param) will just be val_after_min.
        // So this effectively becomes fmaxf(val_after_min, min_value_param).
        float val_after_clamp = fmaxf(fminf(val_after_min, max_value_param), min_value_param);
        
        output[idx] = val_after_clamp;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_min_clamp_hip(torch::Tensor input, float min_value_param, float max_value_param) {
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
    hipLaunchKernelGGL(fused_min_clamp_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       output.data_ptr<float>(),    // Pointer to output data
                       min_value_param,             // min_value parameter
                       max_value_param,             // max_value parameter
                       total_elements               // Total number of elements
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_min_clamp_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_min_clamp_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D convolution, applies Group Normalization,
    then a fused minimum and clamp operation using a custom HIP kernel, and finally dropout.
    """
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super(ModelNew, self).__init__()
        # Initialize the 3D convolution layer and move it to the GPU
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the group normalization layer and move it to the GPU
        self.norm = nn.GroupNorm(groups, out_channels).cuda()
        # Initialize the dropout layer
        self.dropout = nn.Dropout(dropout_p)
        
        # Store the min_value and max_value parameters for the fused kernel
        self.min_value = min_value
        self.max_value = max_value
        
        # Store a reference to the fused HIP operation for min_clamp
        self.fused_min_clamp_op = fused_ops.fused_min_clamp_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation
        x = self.conv(x)
        
        # Apply Group Normalization
        x = self.norm(x)
        
        # Call the fused HIP kernel for the minimum and clamp operations
        x = self.fused_min_clamp_op(x, self.min_value, self.max_value)
        
        # Apply dropout
        x = self.dropout(x)
        
        return x