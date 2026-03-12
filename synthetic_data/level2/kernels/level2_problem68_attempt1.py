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
#include <algorithm>         // For fminf

// Fused kernel for element-wise minimum with a constant and subsequent subtraction of the same constant.
// This kernel operates element-wise on the input tensor.
__global__ void fused_min_subtract_kernel(const float* input, float* output,
                                         float constant_val,
                                         int total_elements) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // 1. Minimum: x = torch.min(x, constant)
        val = fminf(val, constant_val); 
        
        // 2. Subtraction: x = x - constant
        val = val - constant_val;
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_min_subtract_hip(torch::Tensor input, float constant_val) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");

    // Get the total number of elements in the input tensor
    int total_elements = input.numel();
    
    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_min_subtract_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        constant_val,                // Scalar value for min and subtract
        total_elements               // Total number of elements to process
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_min_subtract_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_min_subtract_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (nn.Linear),
    then a fused element-wise minimum and subtraction with a constant using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, constant):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.linear = nn.Linear(in_features, out_features).cuda()
        # Store the constant. Note: self.constant is a nn.Parameter in the original.
        # For the kernel, we pass its scalar value.
        self.constant = nn.Parameter(torch.tensor(constant))
        # Store a reference to the fused HIP kernel function
        self.fused_min_subtract = fused_ops.fused_min_subtract_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the linear transformation
        x = self.linear(x)

        # Call the fused HIP kernel for min and subtract operations
        # We need to extract the scalar value from the nn.Parameter tensor
        constant_scalar_value = self.constant.item()
        return self.fused_min_subtract(x, constant_scalar_value)