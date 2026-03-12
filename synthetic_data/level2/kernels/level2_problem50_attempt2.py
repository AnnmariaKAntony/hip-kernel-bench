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
#include <cmath>             // For basic math functions, if needed

// Fused kernel for element-wise operations:
// 1. x = input + bias
// 2. x = x * scale_val
// This kernel takes the output of avg_pool (input), a bias tensor (C, 1, 1, 1),
// and a scalar scaling factor (scale_val).
__global__ void fused_post_avgpool_kernel(const float* input_ptr, const float* bias_ptr, float* output_ptr,
                                          int N, int C, int D, int H, int W, float scale_val) {
    long long total_elements = (long long)N * C * D * H * W;
    // Calculate the global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCDHW tensor, the index 'idx' corresponds to:
        // n * (C*D*H*W) + c * (D*H*W) + d * (H*W) + h * W + w
        // So, c = (idx / (D*H*W)) % C;
        int c_idx = (idx / ((long long)D * H * W)) % C;

        float val = input_ptr[idx];
        
        // Step 1: Add bias. Bias is (C, 1, 1, 1), so it's indexed only by channel.
        val = val + bias_ptr[c_idx];
        
        // Step 2: Multiply by scale_val
        val = val * scale_val;
        
        output_ptr[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_post_avgpool_hip(torch::Tensor input, torch::Tensor bias, float scale_val) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias tensor must be float32");

    // Ensure input tensor is 5D (N, C, D, H, W)
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");
    // Ensure bias tensor is 4D (C, 1, 1, 1) and its channel dimension matches input's channel dimension
    TORCH_CHECK(bias.dim() == 4, "Bias tensor must be 4-dimensional (C, 1, 1, 1)");
    TORCH_CHECK(bias.size(0) == input.size(1), "Bias channels must match input channels");
    TORCH_CHECK(bias.size(1) == 1 && bias.size(2) == 1 && bias.size(3) == 1, "Bias spatial dimensions must be 1x1x1 for broadcasting");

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
    fused_post_avgpool_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to avg_pool output data
        bias.data_ptr<float>(),      // Pointer to bias data (indexed by channel)
        output.data_ptr<float>(),    // Pointer to output data
        N, C, D, H, W,               // Dimensions passed to the kernel
        scale_val                    // Scalar scaling factor
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_post_avgpool_ops = load_inline(
    name="fused_post_avgpool_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_post_avgpool_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, scaling, average pooling,
    and then fuses bias addition and scaling into a custom HIP kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize PyTorch layers and parameters, moving them to GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        self.scale1 = nn.Parameter(torch.tensor(scale1)).cuda() # scale1 is applied before avg_pool
        self.avg_pool = nn.AvgPool3d(kernel_size=2).cuda()
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        self.scale2 = nn.Parameter(torch.tensor(scale2)).cuda() # scale2 is applied after bias addition

        # Store a reference to the fused HIP operation
        self.fused_op = fused_post_avgpool_ops.fused_post_avgpool_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Apply the first scalar scaling (PyTorch operation)
        x = x * self.scale1

        # Perform average pooling
        x = self.avg_pool(x)

        # Call the fused HIP kernel for the remaining operations:
        # x = x + self.bias
        # x = x * self.scale2
        # Note: self.scale2 is a scalar tensor parameter, we pass its float value to the kernel.
        return self.fused_op(x, self.bias, self.scale2.item())