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
#include <cmath>             // For expf, tanhf, fmaxf, fminf

// Sigmoid activation function
__device__ float sigmoid_func(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Fused kernel for Swish, Divide by 2.0, Clamp (-1.0, 1.0), and Tanh.
// The second Clamp operation in the original PyTorch code is redundant because
// tanh(x) naturally produces values between -1 and 1.
__global__ void fused_swish_divide_clamp_tanh_kernel(
    const float* input,          // Input tensor data (output of GEMM)
    float* output,               // Output tensor data
    float clamp_min,             // Min value for the first Clamp
    float clamp_max,             // Max value for the first Clamp
    int total_elements           // Total number of elements in the tensor
) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // 1. Swish activation: x * sigmoid(x)
        val = val * sigmoid_func(val);
        
        // 2. Divide by 2.0
        val = val / 2.0f;
        
        // 3. Clamp between min_val and max_val
        val = fmaxf(clamp_min, fminf(val, clamp_max)); 
        
        // 4. Tanh activation
        val = tanhf(val); 
        
        // The second clamp is redundant as tanhf output is already in [-1, 1]
        // val = fmaxf(clamp_min, fminf(val, clamp_max)); 
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_swish_divide_clamp_tanh_hip(
    torch::Tensor input
) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");

    // Get the total number of elements in the input tensor
    int total_elements = input.numel();
    
    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Clamp values are fixed at -1.0 and 1.0 based on the problem description
    float clamp_min = -1.0f;
    float clamp_max = 1.0f;

    // Calculate kernel launch parameters
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_swish_divide_clamp_tanh_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // No shared memory, default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       output.data_ptr<float>(),    // Pointer to output data
                       clamp_min,                   // Clamp min value
                       clamp_max,                   // Clamp max value
                       total_elements               // Total number of elements to process
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_swish_divide_clamp_tanh_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_swish_divide_clamp_tanh_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM (nn.Linear), then a fused
    element-wise Swish, division by 2.0, clamp, and Tanh activation using a custom HIP kernel
    for improved performance on AMD GPUs. The second clamp is removed as it's redundant.
    """
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features, bias=bias).cuda()
        
        # Store a reference to the fused HIP kernel function
        self.fused_op = fused_ops.fused_swish_divide_clamp_tanh_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (GEMM)
        x = self.gemm(x)

        # 2. Call the fused HIP kernel for Swish, divide, clamp, and Tanh
        # This replaces:
        # x = x * torch.sigmoid(x)
        # x = x / 2.0
        # x = torch.clamp(x, min=-1.0, max=1.0)
        # x = torch.tanh(x)
        # x = torch.clamp(x, min=-1.0, max=1.0) # This clamp is redundant after tanh
        x = self.fused_op(x)
        
        return x

batch_size = 1024
in_features = 8192
out_features = 8192

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]