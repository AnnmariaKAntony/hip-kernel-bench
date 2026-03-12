import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import os

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code
hip_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs
#include <cmath>             // For expf

// Fused kernel for Bias Add, Scale, and Sigmoid activation
// This kernel takes an NCHW tensor, adds a channel-wise bias,
// multiplies by a channel-wise scale, and then applies the sigmoid activation,
// all in a single pass.
__global__ void fused_bias_scale_sigmoid_kernel(const float* input, const float* bias,
                                                const float* scale, float* output,
                                                int N, int C, int H, int W) {
    int total_elements = N * C * H * W;
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // So, c = (idx / (H*W)) % C;
        int c_idx = (idx / (H * W)) % C;

        float val = input[idx];              // Get input value
        val = val + bias[c_idx];             // Add channel-specific bias
        val = val * scale[c_idx];            // Multiply by channel-specific scale
        val = 1.0f / (1.0f + expf(-val));    // Apply Sigmoid: 1 / (1 + exp(-val))
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_bias_scale_sigmoid_hip(torch::Tensor input, torch::Tensor bias, torch::Tensor scale) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on GPU");
    TORCH_CHECK(scale.is_cuda(), "Scale tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias tensor must be a floating-point type");
    TORCH_CHECK(scale.is_floating_point(), "Scale tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias tensor must be float32");
    TORCH_CHECK(scale.dtype() == torch::kFloat32, "Scale tensor must be float32");

    // Ensure input tensor is 4D (N, C, H, W)
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4-dimensional (N, C, H, W)");
    
    // Ensure bias tensor is 3D (C, 1, 1) and its channel dimension matches input's channel dimension
    TORCH_CHECK(bias.dim() == 3, "Bias tensor must be 3-dimensional (C, 1, 1)");
    TORCH_CHECK(bias.size(0) == input.size(1), "Bias channels must match input channels");
    TORCH_CHECK(bias.size(1) == 1 && bias.size(2) == 1, "Bias spatial dimensions must be 1x1 for broadcasting");

    // Ensure scale tensor is 3D (C, 1, 1) and its channel dimension matches input's channel dimension
    TORCH_CHECK(scale.dim() == 3, "Scale tensor must be 3-dimensional (C, 1, 1)");
    TORCH_CHECK(scale.size(0) == input.size(1), "Scale channels must match input channels");
    TORCH_CHECK(scale.size(1) == 1 && scale.size(2) == 1, "Scale spatial dimensions must be 1x1 for broadcasting");


    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    int total_elements = N * C * H * W;
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_bias_scale_sigmoid_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       bias.data_ptr<float>(),      // Pointer to bias data (will be indexed by channel)
                       scale.data_ptr<float>(),     // Pointer to scale data (will be indexed by channel)
                       output.data_ptr<float>(),    // Pointer to output data
                       N, C, H, W                   // Dimensions passed to the kernel
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_bias_scale_sigmoid_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_bias_scale_sigmoid_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused bias addition, scaling,
    and sigmoid activation using a custom HIP kernel, followed by group normalization.
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        # Initialize the scale parameter and move it to the GPU
        self.scale = nn.Parameter(torch.randn(scale_shape)).cuda()
        # Initialize GroupNorm and move to GPU
        self.group_norm = nn.GroupNorm(num_groups, out_channels).cuda()

        # Store a reference to the fused HIP operation
        self.fused_bias_scale_sigmoid_op = fused_ops.fused_bias_scale_sigmoid_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for bias addition, scaling, and sigmoid
        x = self.fused_bias_scale_sigmoid_op(x, self.bias, self.scale)

        # Perform Group Normalization
        x = self.group_norm(x)
        
        return x