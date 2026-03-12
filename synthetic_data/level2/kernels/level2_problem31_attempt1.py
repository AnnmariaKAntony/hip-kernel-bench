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
#include <algorithm>         // For std::min and std::max, though fminf is used for floats

// Fused kernel for torch.min(x, constant), bias add, and scalar multiplication
// This kernel takes an NCHW tensor, applies a minimum with a constant,
// adds a channel-wise bias, and then multiplies by a scalar scaling factor,
// all in a single pass.
__global__ void fused_min_bias_scale_kernel(const float* input, const float* bias, float* output,
                                            int N, int C, int H, int W,
                                            float constant_value, float scaling_factor) {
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
        
        // 1. Apply torch.min(x, constant_value)
        val = fminf(val, constant_value);    // Element-wise minimum with a constant
        
        // 2. Add channel-specific bias
        val = val + bias[c_idx];             
        
        // 3. Multiply by scalar scaling factor
        val = val * scaling_factor;          
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_min_bias_scale_hip(torch::Tensor input, torch::Tensor bias,
                                       float constant_value, float scaling_factor) {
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
    TORCH_CHECK(bias.size(1) == 1 && bias.size(2) == 1, "Bias spatial dimensions must be 1x1 for broadcasting");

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
    hipLaunchKernelGGL(fused_min_bias_scale_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       bias.data_ptr<float>(),      // Pointer to bias data (will be indexed by channel)
                       output.data_ptr<float>(),    // Pointer to output data
                       N, C, H, W,                  // Dimensions passed to the kernel
                       constant_value,               // Scalar constant for min operation
                       scaling_factor                // Scalar scaling factor
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_min_bias_scale_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_min_bias_scale_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused
    min with constant, bias addition, and scalar multiplication
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        self.constant_value = constant_value
        self.scaling_factor = scaling_factor

        # Store a reference to the fused HIP operation
        self.fused_min_bias_scale_op = fused_ops.fused_min_bias_scale_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for min, bias addition, and scaling
        # The bias tensor (C,1,1) is correctly handled by the kernel logic
        # which indexes its data_ptr based on the channel index.
        # constant_value and scaling_factor are passed as scalars.
        return self.fused_min_bias_scale_op(x, self.bias, self.constant_value, self.scaling_factor)