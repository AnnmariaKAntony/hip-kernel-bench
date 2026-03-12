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

// Fused kernel for bias addition and summation along the channel dimension (dim=1).
// This kernel is optimized for the specific case where the input tensor
// comes from an AdaptiveAvgPool3d((1,1,1)) and thus has shape (N, C, 1, 1, 1).
// The bias tensor is expected to be (C, 1, 1, 1).
// The summation is performed along the channel dimension (dim=1), producing
// an output tensor of shape (N, 1, 1, 1).
__global__ void fused_bias_add_sum_kernel(const float* input, const float* bias, float* output,
                                          int N, int C_out) {
    // Each thread processes one batch (N) element.
    // The total number of threads will be N, and each thread computes
    // the sum for one batch entry.
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (n_idx < N) {
        float current_sum = 0.0f;
        // Loop through all channels for the current batch item.
        // Input tensor is conceptually (N, C_out, 1, 1, 1).
        // Bias tensor is conceptually (C_out, 1, 1, 1).
        // The spatial dimensions (1, 1, 1) are effectively flattened.
        // Flattened index for input[n_idx, c, 0, 0, 0] is n_idx * C_out + c.
        // Flattened index for bias[c, 0, 0, 0] is c.
        for (int c = 0; c < C_out; ++c) {
            current_sum += input[n_idx * C_out + c] + bias[c];
        }
        // Output for sum_dim=1 is (N, 1, 1, 1). Flattened index is n_idx.
        output[n_idx] = current_sum;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_bias_add_sum_hip(torch::Tensor input, torch::Tensor bias, int sum_dim) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias tensor must be float32");

    // Ensure input tensor is 5D (N, C, 1, 1, 1) as expected from AdaptiveAvgPool3d
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, 1, 1, 1)");
    TORCH_CHECK(input.size(2) == 1 && input.size(3) == 1 && input.size(4) == 1,
                "Input tensor spatial dimensions must be 1x1x1 after AdaptiveAvgPool3d");

    // Ensure bias tensor is 4D (C, 1, 1, 1) for broadcasting
    TORCH_CHECK(bias.dim() == 4, "Bias tensor must be 4-dimensional (C, 1, 1, 1)");
    TORCH_CHECK(bias.size(1) == 1 && bias.size(2) == 1 && bias.size(3) == 1,
                "Bias tensor spatial dimensions must be 1x1x1 for broadcasting");

    // Ensure channel dimensions match between input and bias
    TORCH_CHECK(input.size(1) == bias.size(0), "Input channels must match bias channels");

    // This kernel is specifically designed for summation along dimension 1 (channels)
    TORCH_CHECK(sum_dim == 1, "This fused kernel only supports summation along dimension 1 (channels)");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C_out = input.size(1);

    // Create an empty output tensor on the GPU.
    // If sum_dim=1, the output shape will be (N, 1, 1, 1).
    torch::Tensor output = torch::empty({N, 1, 1, 1}, input.options());

    // Calculate kernel launch parameters.
    // Each thread computes the sum for one batch element.
    int total_batch_elements = N;
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_batch_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_bias_add_sum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data (N, C, 1, 1, 1)
        bias.data_ptr<float>(),      // Pointer to bias data (C, 1, 1, 1)
        output.data_ptr<float>(),    // Pointer to output data (N, 1, 1, 1)
        N, C_out                     // Dimensions passed to the kernel
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_bias_add_sum_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_bias_add_sum_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D convolution, divides by a constant, applies max pooling,
    global average pooling, then a fused bias addition and summation along a specific dimension
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        self.divisor = divisor
        self.max_pool = nn.MaxPool3d(pool_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        self.sum_dim = sum_dim
        # Store the fused HIP kernel function
        self.fused_bias_add_sum = fused_ops.fused_bias_add_sum_hip

        # The custom kernel only supports sum_dim=1. If the model is initialized
        # with a different sum_dim, it would be caught by TORCH_CHECK in the wrapper.
        # This check can also be done here for clarity if desired:
        # if self.sum_dim != 1:
        #     raise ValueError("ModelNew's fused kernel currently only supports sum_dim=1.")


    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        x = self.conv(x)
        x = x / self.divisor
        x = self.max_pool(x)
        x = self.global_avg_pool(x)
        
        # Call the fused HIP kernel for bias addition and summation.
        # The sum_dim is passed to the wrapper, which validates it before calling the kernel.
        return self.fused_bias_add_sum(x, self.bias, self.sum_dim)