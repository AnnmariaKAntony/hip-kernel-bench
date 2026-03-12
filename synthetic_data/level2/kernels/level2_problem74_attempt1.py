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
#include <cmath>             // For fmaxf, fminf, etc.

// Fused kernel for:
// 1. x = LeakyReLU(x)
// 2. x = x * multiplier
// 3. x = LeakyReLU(x)
// This kernel takes the output of conv_transpose (input_ptr), a multiplier tensor (C, 1, 1, 1),
// and the negative_slope for LeakyReLU.
__global__ void fused_leaky_relu_mul_leaky_relu_kernel(const float* input_ptr, const float* multiplier_ptr, float* output_ptr,
                                          int N, int C, int D, int H, int W, float negative_slope) {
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
        
        // Step 1: Apply first LeakyReLU
        val = (val > 0.0f) ? val : val * negative_slope;
        
        // Step 2: Multiply by multiplier. Multiplier is (C, 1, 1, 1), so it's indexed only by channel.
        val = val * multiplier_ptr[c_idx];
        
        // Step 3: Apply second LeakyReLU
        val = (val > 0.0f) ? val : val * negative_slope;
        
        output_ptr[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_leaky_relu_mul_leaky_relu_hip(torch::Tensor input, torch::Tensor multiplier, float negative_slope) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(multiplier.is_cuda(), "Multiplier tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(multiplier.is_floating_point(), "Multiplier tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(multiplier.dtype() == torch::kFloat32, "Multiplier tensor must be float32");

    // Ensure input tensor is 5D (N, C, D, H, W)
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");
    // Ensure multiplier tensor is 4D (C, 1, 1, 1) and its channel dimension matches input's channel dimension
    TORCH_CHECK(multiplier.dim() == 4, "Multiplier tensor must be 4-dimensional (C, 1, 1, 1)");
    TORCH_CHECK(multiplier.size(0) == input.size(1), "Multiplier channels must match input channels");
    TORCH_CHECK(multiplier.size(1) == 1 && multiplier.size(2) == 1 && multiplier.size(3) == 1, "Multiplier spatial dimensions must be 1x1x1 for broadcasting");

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
    fused_leaky_relu_mul_leaky_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to conv_transpose output data
        multiplier.data_ptr<float>(),// Pointer to multiplier data (indexed by channel)
        output.data_ptr<float>(),    // Pointer to output data
        N, C, D, H, W,               // Dimensions passed to the kernel
        negative_slope               // LeakyReLU negative slope
    );

    // Optional: Synchronize to catch potential errors from kernel launch (for debugging)
    // hipError_t err = hipGetLastError();
    // TORCH_CHECK(err == hipSuccess, "HIP error: %s", hipGetErrorString(err));

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_leaky_relu_mul_leaky_relu_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_leaky_relu_mul_leaky_relu_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, then a fused
    sequence of LeakyReLU, element-wise multiplication by a learnable parameter,
    and another LeakyReLU using a custom HIP kernel, followed by MaxPool3d.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape):
        super(ModelNew, self).__init__()
        # Initialize PyTorch layers and parameters, moving them to GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape)).cuda()
        self.negative_slope = 0.2 # Store the negative slope for the fused kernel
        self.max_pool = nn.MaxPool3d(kernel_size=2).cuda()

        # Store a reference to the fused HIP operation
        self.fused_op = fused_ops.fused_leaky_relu_mul_leaky_relu_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Call the fused HIP kernel for the sequence:
        # LeakyReLU(x) -> x * self.multiplier -> LeakyReLU(x)
        x = self.fused_op(x, self.multiplier, self.negative_slope)

        # Perform max pooling operation
        x = self.max_pool(x)
        return x