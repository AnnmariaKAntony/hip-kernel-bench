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
#include <cmath>             // For tanhf

// Fused kernel for Tanh activation, scalar scaling, and channel-wise bias addition.
// This kernel takes an input tensor (N, C, H, W), applies Tanh element-wise,
// then multiplies each element by a global scalar `scaling_factor_val`,
// and finally adds a channel-specific bias (broadcasted across spatial and batch dimensions).
__global__ void fused_tanh_scale_add_kernel(const float* input, float* output,
                                            float scaling_factor_val, const float* bias,
                                            int N, int C, int H, int W) {
    int total_elements = N * C * H * W;
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // So, c_idx = (idx / (H * W)) % C;
        int c_idx = (idx / ((long long)H * W)) % C;

        float val = input[idx];

        // 1. Tanh activation
        val = tanhf(val);

        // 2. Scalar scaling
        val = val * scaling_factor_val;

        // 3. Channel-wise bias addition
        // The bias tensor is (C, 1, 1), so we index it only by the channel.
        val = val + bias[c_idx];
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_tanh_scale_add_hip(torch::Tensor input, float scaling_factor_val, torch::Tensor bias) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on GPU");

    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias tensor must be a floating-point type");

    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias tensor must be float32");

    // Ensure input tensor is 4D (N, C, H, W)
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4-dimensional (N, C, H, W)");
    
    // Ensure bias tensor is 3D (C, 1, 1) and its channel dimension matches input's channel dimension
    TORCH_CHECK(bias.dim() == 3, "Bias tensor must be 3-dimensional (C, 1, 1)");
    TORCH_CHECK(bias.size(0) == input.size(1), "Bias channels must match input channels");
    TORCH_CHECK(bias.size(1) == 1 && bias.size(2) == 1,
                "Bias spatial dimensions must be 1x1 for broadcasting");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    long long total_elements = (long long)N * C * H * W;
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_tanh_scale_add_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input.data_ptr<float>(),           // Pointer to input data
                       output.data_ptr<float>(),          // Pointer to output data
                       scaling_factor_val,                // Scalar scaling factor
                       bias.data_ptr<float>(),            // Pointer to bias data (indexed by channel)
                       N, C, H, W                         // Dimensions passed to the kernel
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_tanh_scale_add_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_tanh_scale_add_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused sequence of
    Tanh activation, scalar scaling, and channel-wise bias addition using a custom HIP kernel,
    followed by max-pooling.
    """
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the 2D convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        
        # Store the scalar scaling factor
        self.scaling_factor = scaling_factor
        
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()

        # Initialize the MaxPool2d layer and move it to the GPU
        self.max_pool = nn.MaxPool2d(pool_kernel_size).cuda()

        # Store a reference to the fused HIP operation
        self.fused_op = fused_ops.fused_tanh_scale_add_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 2D convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for Tanh, scalar scaling, and channel-wise bias addition
        # The scaling_factor is a scalar, and bias is a (C, 1, 1) tensor.
        x = self.fused_op(x, self.scaling_factor, self.bias)
        
        # Perform max-pooling operation
        x = self.max_pool(x)
        
        return x