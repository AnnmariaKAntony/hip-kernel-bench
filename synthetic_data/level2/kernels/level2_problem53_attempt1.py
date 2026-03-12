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
#include <cmath>             // For erff, fmaxf, fminf

// Explicitly define the constant 1/sqrt(2) for float precision.
const float M_SQRT1_2F = 0.7071067811865475f; // Equivalent to 1.0f / sqrtf(2.0f)

// GELU approximation function using erf
__device__ float gelu_approx(float x) {
    // GELU approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
    return 0.5f * x * (1.0f + erff(x * M_SQRT1_2F)); 
}

// Fused kernel for element-wise scaling, Hardtanh, and GELU activation.
// This kernel operates element-wise on the input tensor.
__global__ void fused_scale_hardtanh_gelu_kernel(
    const float* input,          // Input tensor data
    float* output,               // Output tensor data
    float scaling_factor,        // Scalar for multiplication
    float hardtanh_min,          // Min value for Hardtanh
    float hardtanh_max,          // Max value for Hardtanh
    int total_elements           // Total number of elements in the tensor
) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // 1. Scaling: x = x * scaling_factor
        val = val * scaling_factor;
        
        // 2. Hardtanh: x = max(min_val, min(x, max_val))
        val = fmaxf(hardtanh_min, fminf(val, hardtanh_max)); 
        
        // 3. GELU: x = gelu_approx(x)
        val = gelu_approx(val); 
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_scale_hardtanh_gelu_hip(
    torch::Tensor input, 
    float scaling_factor, 
    float hardtanh_min, 
    float hardtanh_max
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
    hipLaunchKernelGGL(fused_scale_hardtanh_gelu_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // No shared memory, default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       output.data_ptr<float>(),    // Pointer to output data
                       scaling_factor,              // Scalar value for multiplication
                       hardtanh_min,                // Hardtanh min value
                       hardtanh_max,                // Hardtanh max value
                       total_elements               // Total number of elements to process
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_scale_hardtanh_gelu_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_scale_hardtanh_gelu_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM (nn.Linear), then a fused
    element-wise scaling, Hardtanh, and GELU activation using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features).cuda()
        self.scaling_factor = scaling_factor
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max
        
        # Store a reference to the fused HIP kernel function
        self.fused_op = fused_ops.fused_scale_hardtanh_gelu_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (GEMM)
        x = self.gemm(x)

        # 2. Call the fused HIP kernel for scaling, Hardtanh, and GELU
        x = self.fused_op(x, self.scaling_factor, self.hardtanh_min, self.hardtanh_max)
        
        return x

batch_size = 2048
in_features = 8192
out_features = 8192
scaling_factor = 0.5
hardtanh_min = -2
hardtanh_max = 2

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max]