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
#include <algorithm>         // For fmaxf (ReLU)

// Fused kernel for subtraction, multiplication, and ReLU activation.
// This kernel operates element-wise on the input tensor.
__global__ void fused_post_linear_kernel(const float* input, float* output,
                                         float subtract_val, float multiply_val,
                                         int total_elements) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // 1. Subtraction: x = x - subtract_value
        val = val - subtract_val;
        
        // 2. Multiplication: x = x * multiply_value
        val = val * multiply_val;
        
        // 3. ReLU: x = torch.relu(x) (i.e., max(0, x))
        val = fmaxf(0.0f, val); 
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_post_linear_hip(torch::Tensor input, float subtract_val, float multiply_val) {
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
    fused_post_linear_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        subtract_val,                // Scalar value for subtraction
        multiply_val,                // Scalar value for multiplication
        total_elements               // Total number of elements to process
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_post_linear_ops = load_inline(
    name="fused_post_linear_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_post_linear_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (nn.Linear), then a fused
    subtraction, multiplication, and ReLU activation using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.linear = nn.Linear(in_features, out_features).cuda()
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value
        # Store a reference to the fused HIP kernel function
        self.fused_post_linear = fused_post_linear_ops.fused_post_linear_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the linear transformation
        x = self.linear(x)

        # Call the fused HIP kernel for subtraction, multiplication, and ReLU
        return self.fused_post_linear(x, self.subtract_value, self.multiply_value)