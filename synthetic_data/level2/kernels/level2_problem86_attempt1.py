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
#include <cmath>             // For erff (error function) and sqrtf

// Define M_SQRT1_2F if not already defined (1.0f / sqrtf(2.0f))
#ifndef M_SQRT1_2F
#define M_SQRT1_2F 0.70710678118f
#endif

// Fused kernel for element-wise division by a scalar and GELU activation.
// This kernel operates element-wise on the input tensor.
__global__ void fused_divide_gelu_kernel(const float* input, float* output,
                                         float divisor_val,
                                         int total_elements) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // 1. Division: x = x / divisor
        val = val / divisor_val;
        
        // 2. GELU activation: x = 0.5 * x * (1 + erf(x / sqrt(2)))
        // Using the approximation commonly found in PyTorch for GELU
        val = 0.5f * val * (1.0f + erff(val * M_SQRT1_2F)); 
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_divide_gelu_hip(torch::Tensor input, float divisor_val) {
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
    hipLaunchKernelGGL(fused_divide_gelu_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // No shared memory, default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       output.data_ptr<float>(),    // Pointer to output data
                       divisor_val,                 // Scalar value for division
                       total_elements               // Total number of elements to process
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_divide_gelu_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_divide_gelu_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (nn.Linear),
    then a fused division by a scalar and GELU activation using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, input_size, output_size, divisor):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.linear = nn.Linear(input_size, output_size).cuda()
        self.divisor = divisor
        # Store a reference to the fused HIP kernel function
        self.fused_divide_gelu = fused_ops.fused_divide_gelu_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the linear transformation
        x = self.linear(x)

        # Call the fused HIP kernel for division and GELU activation
        return self.fused_divide_gelu(x, self.divisor)