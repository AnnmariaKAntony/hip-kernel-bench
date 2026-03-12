import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code
hip_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs
#include <algorithm>         // For fmaxf, potentially for other math ops if needed

// Fused kernel for element-wise multiplication and LeakyReLU activation.
// This kernel operates element-wise on the input tensor.
__global__ void fused_multiply_leaky_relu_kernel(const float* input, float* output,
                                                 float multiplier_val, float negative_slope_val,
                                                 int total_elements) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // 1. Multiplication: x = x * multiplier
        val = val * multiplier_val;
        
        // 2. LeakyReLU: x = (x > 0) ? x : x * negative_slope
        val = (val > 0.0f) ? val : val * negative_slope_val; 
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_multiply_leaky_relu_hip(torch::Tensor input, float multiplier_val, float negative_slope_val) {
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
    fused_multiply_leaky_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        multiplier_val,              // Scalar value for multiplication
        negative_slope_val,          // Scalar value for LeakyReLU negative slope
        total_elements               // Total number of elements to process
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_multiply_leaky_relu_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_multiply_leaky_relu_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a Gemm (nn.Linear), then a fused
    element-wise multiplication and LeakyReLU activation using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features).cuda()
        self.multiplier = multiplier
        self.negative_slope = negative_slope
        # Store a reference to the fused HIP kernel function
        self.fused_op = fused_ops.fused_multiply_leaky_relu_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the linear transformation
        x = self.gemm(x)

        # Call the fused HIP kernel for multiplication and LeakyReLU
        return self.fused_op(x, self.multiplier, self.negative_slope)

batch_size = 1024
in_features  = 8192  
out_features = 8192
multiplier = 2.0
negative_slope = 0.1

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, multiplier, negative_slope]