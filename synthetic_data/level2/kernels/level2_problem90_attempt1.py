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
#include <cmath>             // For erff, sqrtf, fmaxf, fminf

// Fused kernel for LeakyReLU, element-wise addition with a channel-wise tensor,
// clamping, and GELU activation.
// Input tensor shape: (N, C, D, H, W)
// Sum tensor shape: (C, 1, 1, 1)
__global__ void fused_leakyrelu_add_clamp_gelu_kernel(const float* input, const float* sum_tensor, float* output,
                                                   int N, int C, int D, int H, int W,
                                                   float leaky_relu_slope, float clamp_min, float clamp_max) {
    long long total_elements = (long long)N * C * D * H * W;
    // Calculate the global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCDHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*D*H*W) + c * (D*H*W) + d * (H*W) + h * W + w
        // So, c = (idx / (D * H * W)) % C;
        int c_idx = (idx / ((long long)D * H * W)) % C;

        float val = input[idx];

        // 1. LeakyReLU: val if val > 0 else val * leaky_relu_slope
        val = (val > 0) ? val : val * leaky_relu_slope;

        // 2. Element-wise addition by channel-specific sum_tensor
        // The sum_tensor is (C, 1, 1, 1), so sum_tensor[c_idx] is correct for broadcasting.
        val = val + sum_tensor[c_idx];

        // 3. Clamp: max(clamp_min, min(clamp_max, val))
        val = fmaxf(clamp_min, fminf(clamp_max, val));

        // 4. GELU (using approximation with erff, matching PyTorch's default 'tanh' approximation if not specified)
        // PyTorch's default GELU is 0.5 * x * (1 + erf(x / sqrt(2)))
        const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
        val = 0.5f * val * (1.0f + erff(val * INV_SQRT2_F));
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_leakyrelu_add_clamp_gelu_hip(torch::Tensor input, torch::Tensor sum_tensor,
                                              float leaky_relu_slope, float clamp_min, float clamp_max) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(sum_tensor.is_cuda(), "Sum tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(sum_tensor.is_floating_point(), "Sum tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(sum_tensor.dtype() == torch::kFloat32, "Sum tensor must be float32");

    // Ensure input tensor is 5D (N, C, D, H, W)
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");
    // Ensure sum_tensor is 4D (C, 1, 1, 1) and its channel dimension matches input's channel dimension
    TORCH_CHECK(sum_tensor.dim() == 4, "Sum tensor must be 4-dimensional (C, 1, 1, 1)");
    TORCH_CHECK(sum_tensor.size(0) == input.size(1), "Sum tensor channels must match input channels");
    TORCH_CHECK(sum_tensor.size(1) == 1 && sum_tensor.size(2) == 1 && sum_tensor.size(3) == 1,
                "Sum tensor spatial dimensions must be 1x1x1 for broadcasting");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    long long total_elements = (long long)N * C * D * H * W;
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_leakyrelu_add_clamp_gelu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        sum_tensor.data_ptr<float>(),// Pointer to sum_tensor data (indexed by channel)
        output.data_ptr<float>(),    // Pointer to output data
        N, C, D, H, W,               // Dimensions passed to the kernel
        leaky_relu_slope,            // Leaky ReLU negative slope
        clamp_min,                   // Clamp min value
        clamp_max                    // Clamp max value
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_leakyrelu_add_clamp_gelu_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_leakyrelu_add_clamp_gelu_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D convolution, then a fused sequence of
    LeakyReLU, element-wise addition, clamping, and GELU activations
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super(ModelNew, self).__init__()
        # Initialize the 3D convolution layer and move it to the GPU
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the sum_tensor parameter and move it to the GPU
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape)).cuda()
        # Store constants for the fused kernel
        self.leaky_relu_slope = 0.2
        self.clamp_min = -1.0
        self.clamp_max = 1.0

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for LeakyReLU, add, clamp, and GELU
        # The sum_tensor (C,1,1,1) is correctly handled by the kernel logic
        # which indexes its data_ptr based on the channel index.
        return fused_ops.fused_leakyrelu_add_clamp_gelu_hip(
            x, self.sum_tensor, self.leaky_relu_slope, self.clamp_min, self.clamp_max
        )