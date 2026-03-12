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
// Removed: #include <hip/hip_math.h> // This header is not standard and caused the compilation error.
                            // expf, logf, tanhf are typically available via hip/hip_runtime.h or standard C++ math headers.

// Helper function for Mish activation
__device__ inline float mish_activation(float x) {
    // Mish(x) = x * tanh(softplus(x))
    // softplus(x) = log(1 + exp(x))
    // The device-side versions of expf, logf, tanhf are available via hip/hip_runtime.h
    return x * tanhf(logf(1.0f + expf(x)));
}

// Fused Mish-Mish Kernel
// This kernel takes the output of a convolution and applies the Mish activation
// function twice, element-wise.
__global__ void fused_mish_mish_kernel(const float* input, float* output, int total_elements) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // Apply first Mish activation
        val = mish_activation(val);
        
        // Apply second Mish activation
        val = mish_activation(val);
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_mish_mish_hip(torch::Tensor input) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");


    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    int total_elements = input.numel();
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_mish_mish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        total_elements               // Total number of elements to process
    );

    // Optional: Check for HIP errors after kernel launch (e.g., using TORCH_CHECK(hipGetLastError() == hipSuccess, ...))
    // For simplicity and to match the example format, explicit error checking is omitted here.

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_mish_mish = load_inline(
    name="fused_mish_mish_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_mish_mish_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
    # extra_hip_cflags=["-O3", "-ffast-math"], # Example: Add optimization flags if needed
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused double Mish activation
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        # In a typical PyTorch workflow, the input x would already be on the correct device.
        # Adding .cuda() here ensures it for standalone testing, but might be redundant
        # if the input is already handled by a DataLoader or prior operations on GPU.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for the double Mish activation
        return fused_mish_mish.fused_mish_mish_hip(x)