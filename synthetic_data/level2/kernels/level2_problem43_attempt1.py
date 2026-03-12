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
#include <cmath>             // For expf, logf, fmaxf
#include <limits>            // For std::numeric_limits

// Fused kernel for LogSumExp along channel dimension (dim=1) with keepdim=True, followed by ReLU.
// Input tensor is assumed to be 5D (N, C, D, H, W).
// Output tensor will be 5D (N, 1, D, H, W).
__global__ void fused_logsumexp_relu_kernel(const float* input, float* output,
                                            int N, int C, int D, int H, int W) {
    // Each thread processes one (N, D, H, W) coordinate in the output tensor.
    // The total number of output elements (excluding the reduced C dimension) is N * D * H * W.
    long long total_output_elements = (long long)N * D * H * W;
    long long out_idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (out_idx < total_output_elements) {
        // Recover N, D, H, W indices from the linear output index
        long long current_w = out_idx % W;
        long long temp = out_idx / W;
        long long current_h = temp % H;
        temp /= H;
        long long current_d = temp % D;
        long long current_n = temp / D;

        // Strides for input tensor (N, C, D, H, W)
        long long stride_W = 1;
        long long stride_H = W;
        long long stride_D = H * W;
        long long stride_C = D * H * W;
        long long stride_N = C * D * H * W;

        // --- LogSumExp calculation (stable version) ---
        // Pass 1: Find max_val for numerical stability
        // Initialize with negative infinity from cmath or limits
        float max_val = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < C; ++c) {
            long long input_linear_idx = current_n * stride_N + c * stride_C +
                                         current_d * stride_D + current_h * stride_H +
                                         current_w * stride_W;
            max_val = fmaxf(max_val, input[input_linear_idx]);
        }

        // Pass 2: Sum exponentials
        float sum_exp = 0.0f;
        for (int c = 0; c < C; ++c) {
            long long input_linear_idx = current_n * stride_N + c * stride_C +
                                         current_d * stride_D + current_h * stride_H +
                                         current_w * stride_W;
            sum_exp += expf(input[input_linear_idx] - max_val);
        }

        float logsumexp_result = max_val + logf(sum_exp);

        // --- ReLU activation ---
        float final_result = fmaxf(0.0f, logsumexp_result);

        // Write result to output tensor
        output[out_idx] = final_result;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_logsumexp_relu_hip(torch::Tensor input) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");

    // Ensure input tensor is 5D (N, C, D, H, W)
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create an empty output tensor on the GPU.
    // LogSumExp along dim=1 (C) with keepdim=True results in shape (N, 1, D, H, W).
    torch::Tensor output = torch::empty({N, 1, D, H, W}, input.options());

    // Calculate kernel launch parameters.
    // Each thread processes one (N, D, H, W) coordinate.
    long long total_output_elements = (long long)N * D * H * W;
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_output_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_logsumexp_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        N, C, D, H, W                // Dimensions passed to the kernel
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_logsumexp_relu_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_logsumexp_relu_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D convolution, max pooling, then a fused
    LogSumExp (along channel dimension) and ReLU activation using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        # Initialize the 3D convolution layer and move it to the GPU
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        # Initialize the MaxPool3d layer. It will operate on the GPU if input is on GPU.
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)
        
        # Store a reference to the fused HIP operation
        self.fused_logsumexp_relu = fused_ops.fused_logsumexp_relu_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation
        x = self.conv(x)
        # Perform the Max Pooling operation
        x = self.max_pool(x)
        
        # Call the fused HIP kernel for LogSumExp and ReLU
        return self.fused_logsumexp_relu(x)