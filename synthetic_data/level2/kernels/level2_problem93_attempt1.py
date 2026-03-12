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
#include <cmath>             // For erff, fminf

// Device function for GELU activation using the approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
__device__ float gelu_activation(float x) {
    // Constant for 1 / sqrt(2)
    const float INV_SQRT2_F = 0.70710678118f;
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

// Fused kernel for:
// 1. x = x + add_value (element-wise scalar addition)
// 2. x = torch.min(x, 0.0) (element-wise minimum with 0.0)
// 3. x = torch.nn.functional.gelu(x) (element-wise GELU activation)
// 4. x = x * multiply_value (element-wise scalar multiplication)
__global__ void fused_add_min_gelu_mul_kernel(
    const float* input,
    float* output,
    long long total_elements,
    float add_value,
    float multiply_value
) {
    // Calculate the global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];

        // 1. Add scalar value
        val = val + add_value;

        // 2. Minimum with 0.0
        val = fminf(val, 0.0f);

        // 3. GELU activation
        val = gelu_activation(val);

        // 4. Scalar multiplication
        val = val * multiply_value;

        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_add_min_gelu_mul_hip(
    torch::Tensor input,
    float add_value,
    float multiply_value
) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    // Ensure input tensor is at least 1-dimensional, numel() handles all shapes.

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    long long total_elements = input.numel();
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_add_min_gelu_mul_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        total_elements,              // Total number of elements to process
        add_value,                   // Scalar value to add
        multiply_value               // Scalar value to multiply
    );

    // Optional: Synchronize to catch potential errors from kernel launch (for debugging)
    // hipError_t err = hipGetLastError();
    // TORCH_CHECK(err == hipSuccess, "HIP error: %s", hipGetErrorString(err));

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops_extension = load_inline(
    name="fused_add_min_gelu_mul_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_add_min_gelu_mul_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a transposed convolution, then a fused
    scalar addition, minimum with zero, GELU activation, and scalar multiplication
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride).cuda()
        
        # Store scalar parameters to pass to the fused kernel
        self.add_value = add_value
        self.multiply_value = multiply_value
        
        # Store a reference to the fused HIP operation
        self.fused_kernel_op = fused_ops_extension.fused_add_min_gelu_mul_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for the remaining operations:
        # x = x + self.add_value
        # x = torch.min(x, torch.tensor(0.0, device=x.device))
        # x = torch.nn.functional.gelu(x)
        # x = x * self.multiply_value
        return self.fused_kernel_op(x, self.add_value, self.multiply_value)