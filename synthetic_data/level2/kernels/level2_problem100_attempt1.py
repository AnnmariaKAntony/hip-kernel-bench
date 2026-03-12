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
#include <cmath>             // For fmaxf

// Fused kernel for clamp (min_value) and division by a scalar.
// Each thread processes one element of the input tensor.
__global__ void fused_clamp_div_kernel(const float* input_ptr, float* output_ptr,
                                       long long total_elements, float min_value, float divisor) {
    // Calculate the global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input_ptr[idx];

        // 1. Clamp operation: equivalent to torch.clamp(val, min=min_value)
        val = fmaxf(val, min_value);

        // 2. Division operation: equivalent to val / divisor
        val = val / divisor;

        output_ptr[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_clamp_div_hip(torch::Tensor input, float min_value, float divisor) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor 'input' must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor 'input' must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor 'input' must be float32");
    // numel() handles any tensor shape, so no specific dimension check needed beyond that.

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    long long total_elements = input.numel();
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_clamp_div_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        total_elements,              // Total number of elements to process
        min_value,                   // Scalar min_value for clamping
        divisor                      // Scalar divisor for division
    );

    // Optional: Synchronize to catch potential errors from kernel launch (for debugging)
    // hipError_t err = hipGetLastError();
    // TORCH_CHECK(err == hipSuccess, "HIP error: %s", hipGetErrorString(err));

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_clamp_div_ops = load_inline(
    name="fused_clamp_div_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_clamp_div_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, then fuses
    the clamp (min_value) and division operations into a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        
        # Store scalar parameters to pass to the fused kernel
        self.min_value = min_value
        self.divisor = divisor
        
        # Store a reference to the fused HIP operation
        self.fused_op = fused_clamp_div_ops.fused_clamp_div_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for the remaining operations:
        # x = torch.clamp(x, min=self.min_value)
        # x = x / self.divisor
        return self.fused_op(x, self.min_value, self.divisor)