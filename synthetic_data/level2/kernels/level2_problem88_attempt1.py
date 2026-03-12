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
#include <cmath>             // For expf

// Sigmoid activation function
__device__ float sigmoid_func(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Fused kernel for Swish, element-wise Multiplication, and another Swish.
// This kernel operates element-wise on the input tensor.
__global__ void fused_swish_mul_swish_kernel(
    const float* input,          // Input tensor data (output of GroupNorm), shape (batch_size, out_features)
    const float* multiply_weight,// Weight tensor for multiplication, shape (out_features,)
    float* output,               // Output tensor data
    int total_elements,          // Total number of elements in the input tensor (batch_size * out_features)
    int out_features             // Dimension M (out_features) for indexing multiply_weight
) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // 1. First Swish activation: x * sigmoid(x)
        // Equivalent to: val = val * sigmoid_func(val);
        val = val * sigmoid_func(val);
        
        // 2. Element-wise multiplication with multiply_weight
        // multiply_weight is (out_features,), so we need to index it based on the feature dimension.
        // idx is global element index. feature_idx = idx % out_features.
        int feature_idx = idx % out_features;
        val = val * multiply_weight[feature_idx];
        
        // 3. Second Swish activation: x * sigmoid(x)
        // Equivalent to: val = val * sigmoid_func(val);
        val = val * sigmoid_func(val);
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_swish_mul_swish_hip(
    torch::Tensor input,
    torch::Tensor multiply_weight_tensor
) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    
    TORCH_CHECK(multiply_weight_tensor.is_cuda(), "Multiply weight tensor must be on GPU");
    TORCH_CHECK(multiply_weight_tensor.is_floating_point(), "Multiply weight tensor must be a floating-point type");
    TORCH_CHECK(multiply_weight_tensor.dtype() == torch::kFloat32, "Multiply weight tensor must be float32");
    TORCH_CHECK(multiply_weight_tensor.dim() == 1, "Multiply weight tensor must be 1D for broadcasting");


    // Get the total number of elements in the input tensor
    int total_elements = input.numel();
    int out_features = input.size(-1); // Last dimension corresponds to out_features

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_swish_mul_swish_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // No shared memory, default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       multiply_weight_tensor.data_ptr<float>(), // Pointer to multiply_weight data
                       output.data_ptr<float>(),    // Pointer to output data
                       total_elements,              // Total number of elements to process
                       out_features                 // Number of features for indexing multiply_weight
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_swish_mul_swish_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_swish_mul_swish_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM, GroupNorm, then a fused
    element-wise Swish, Multiplication, and another Swish activation using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features).cuda()
        # Initialize GroupNorm and move it to the GPU
        self.group_norm = nn.GroupNorm(num_groups, out_features).cuda()
        
        # Original multiply_weight is a nn.Parameter, so it needs to be on GPU too.
        # Ensure it's on the correct device during initialization.
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape)).cuda() 
        
        # Store a reference to the fused HIP kernel function
        self.fused_op = fused_ops.fused_swish_mul_swish_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (GEMM)
        x = self.gemm(x)

        # 2. Perform GroupNorm
        x = self.group_norm(x)

        # 3. Call the fused HIP kernel for Swish, Multiply, and Swish
        # This replaces the following sequence of PyTorch operations:
        # x = x * torch.sigmoid(x)
        # x = x * self.multiply_weight
        # x = x * torch.sigmoid(x)
        x = self.fused_op(x, self.multiply_weight)
        
        return x