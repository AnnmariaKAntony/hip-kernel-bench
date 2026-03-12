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
#include <cmath>             // For expf

// Device function for Sigmoid activation
__device__ float sigmoid_device(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Fused kernel for element-wise Sigmoid, Scaling, and Residual Add.
// This kernel takes the output of the GEMM and performs:
// output[idx] = (sigmoid(input[idx]) * scaling_factor) + input[idx]
__global__ void fused_sigmoid_scaling_residual_kernel(
    const float* input,          // Input tensor data (output of GEMM)
    float* output,               // Output tensor data
    float scaling_factor,        // Scalar for multiplication
    int total_elements           // Total number of elements in the tensor
) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // 1. Sigmoid: val = sigmoid(val)
        float sigmoid_val = sigmoid_device(val);
        
        // 2. Scaling: scaled_val = sigmoid_val * scaling_factor
        float scaled_val = sigmoid_val * scaling_factor;
        
        // 3. Residual Add: output = scaled_val + original_val
        output[idx] = scaled_val + val; 
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_sigmoid_scaling_residual_hip(
    torch::Tensor input, 
    float scaling_factor
) {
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
    hipLaunchKernelGGL(fused_sigmoid_scaling_residual_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // No shared memory, default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       output.data_ptr<float>(),    // Pointer to output data
                       scaling_factor,              // Scalar value for scaling
                       total_elements               // Total number of elements to process
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_sigmoid_scaling_residual_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_sigmoid_scaling_residual_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM (nn.Linear), then a fused
    Sigmoid, Scaling, and Residual Add using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, input_size, hidden_size, scaling_factor):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(input_size, hidden_size).cuda()
        self.scaling_factor = scaling_factor
        
        # Store a reference to the fused HIP kernel function
        self.fused_op = fused_ops.fused_sigmoid_scaling_residual_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (GEMM)
        # The output 'x' here will serve as both the input to sigmoid and the 'original_x' for residual add
        x = self.gemm(x)

        # 2. Call the fused HIP kernel for Sigmoid, Scaling, and Residual Add
        # The 'x' tensor is used as both the input to the fused operation and the residual branch.
        x = self.fused_op(x, self.scaling_factor)
        
        return x