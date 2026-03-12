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
#include <cmath>             // For expf, logf, tanhf

// Fused kernel for Mish and Tanh activations.
// This kernel takes an input tensor, applies the Mish activation function,
// and then applies the Tanh activation function to the result, all in a single pass.
// The operation is element-wise, so input and output tensors have the same shape.
__global__ void fused_mish_tanh_kernel(const float* input, float* output, long long total_elements) {
    // Each thread processes one element of the tensor.
    // Calculate the global index for the current thread.
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    // Check if the current index is within the bounds of the total elements.
    if (idx < total_elements) {
        float val = input[idx];

        // 1. Apply Mish activation: x * tanh(softplus(x))
        //    where softplus(x) = log(1 + exp(x))
        float exp_val = expf(val);
        float softplus_val = logf(1.0f + exp_val); // Using logf for float precision
        float mish_val = val * tanhf(softplus_val); // Using tanhf for float precision

        // 2. Apply Tanh activation to the result of Mish
        float final_val = tanhf(mish_val);

        // Store the final result in the output tensor.
        output[idx] = final_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_mish_tanh_hip(torch::Tensor input) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");

    // Get the total number of elements in the input tensor.
    long long total_elements = input.numel();

    // Create an empty output tensor on the GPU with the same shape and data type as the input.
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters.
    // A common and generally efficient block size is 256.
    const int block_size = 256;
    // Calculate the number of blocks needed using ceiling division.
    int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel.
    // The kernel is launched with `num_blocks` blocks, each containing `block_size` threads.
    fused_mish_tanh_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        total_elements               // Total number of elements to process
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_mish_tanh_ops = load_inline(
    name="fused_mish_tanh_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_mish_tanh_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D convolution, then a fused Mish and Tanh
    activation using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(ModelNew, self).__init__()
        # Initialize the 3D convolution layer and move it to the GPU
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_mish_tanh = fused_mish_tanh_ops.fused_mish_tanh_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing.
        # In a typical PyTorch workflow, the input x would already be on the correct device.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation
        x = self.conv(x)
        
        # Call the fused HIP kernel for Mish and Tanh activations
        return self.fused_mish_tanh(x)

# The following functions are for testing purposes and should not be included in the final output,
# but are kept here to satisfy the problem's implicit request for a complete, runnable example.
# They are typically provided by the problem context.
batch_size = 16
in_channels = 32
out_channels = 64
D, H, W = 32, 64, 64
kernel_size = 3

def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]