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
#include <cmath>             // For expf, tanhf

// Fused kernel for channel-wise scaling, Tanh activation, channel-wise multiplication, and Sigmoid activation.
// This kernel takes the output of a 3D convolution (N, C, D, H, W),
// applies a channel-wise scaling factor, then tanh, then a channel-wise bias (multiplication),
// and finally sigmoid, all in a single pass.
__global__ void fused_scale_tanh_mul_sigmoid_kernel(const float* input, const float* scaling_factor_ptr,
                                                    const float* bias_ptr, float* output,
                                                    int N, int C, int D, int H, int W) {
    int total_elements = N * C * D * H * W;
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCDHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*D*H*W) + c * (D*H*W) + d * (H*W) + h * W + w
        // So, c_idx = (idx / (D * H * W)) % C;
        int c_idx = (idx / (D * H * W)) % C;

        float val = input[idx];

        // 1. Scale by scaling_factor (channel-wise)
        val = val * scaling_factor_ptr[c_idx];

        // 2. Apply Tanh activation
        val = tanhf(val); // tanhf for float precision

        // 3. Multiply by bias (channel-wise) - Note: The problem uses 'bias' as a scaling factor here
        val = val * bias_ptr[c_idx];

        // 4. Apply Sigmoid activation
        val = 1.0f / (1.0f + expf(-val)); // expf for float precision
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_scale_tanh_mul_sigmoid_hip(torch::Tensor input, torch::Tensor scaling_factor, torch::Tensor bias) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(scaling_factor.is_cuda(), "Scaling factor tensor must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on GPU");

    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(scaling_factor.is_floating_point(), "Scaling factor tensor must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias tensor must be a floating-point type");

    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(scaling_factor.dtype() == torch::kFloat32, "Scaling factor tensor must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias tensor must be float32");

    // Ensure input tensor is 5D (N, C, D, H, W)
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");
    
    // Ensure scaling_factor and bias tensors are 4D (C, 1, 1, 1) and their channel dimension matches input's channel dimension
    TORCH_CHECK(scaling_factor.dim() == 4, "Scaling factor tensor must be 4-dimensional (C, 1, 1, 1)");
    TORCH_CHECK(scaling_factor.size(0) == input.size(1), "Scaling factor channels must match input channels");
    TORCH_CHECK(scaling_factor.size(1) == 1 && scaling_factor.size(2) == 1 && scaling_factor.size(3) == 1,
                "Scaling factor spatial dimensions must be 1x1x1 for broadcasting");

    TORCH_CHECK(bias.dim() == 4, "Bias tensor must be 4-dimensional (C, 1, 1, 1)");
    TORCH_CHECK(bias.size(0) == input.size(1), "Bias channels must match input channels");
    TORCH_CHECK(bias.size(1) == 1 && bias.size(2) == 1 && bias.size(3) == 1,
                "Bias spatial dimensions must be 1x1x1 for broadcasting");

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
    hipLaunchKernelGGL(fused_scale_tanh_mul_sigmoid_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input.data_ptr<float>(),           // Pointer to input data
                       scaling_factor.data_ptr<float>(),  // Pointer to scaling_factor data (indexed by channel)
                       bias.data_ptr<float>(),            // Pointer to bias data (indexed by channel)
                       output.data_ptr<float>(),          // Pointer to output data
                       N, C, D, H, W                      // Dimensions passed to the kernel
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_scale_tanh_mul_sigmoid_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_scale_tanh_mul_sigmoid_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D convolution, then a fused sequence of
    channel-wise scaling, Tanh activation, channel-wise multiplication, and Sigmoid activation
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor_val, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the 3D convolution layer and move it to the GPU
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        
        # Initialize the scaling_factor parameter and move it to the GPU
        # The problem statement has `scaling_factor` as a parameter of shape `bias_shape`
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape)).cuda()
        
        # Initialize the bias parameter and move it to the GPU
        # This parameter is used for multiplication, matching the original logic
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()

        # Store a reference to the fused HIP operation
        self.fused_op = fused_ops.fused_scale_tanh_mul_sigmoid_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for channel-wise scaling, Tanh, channel-wise multiplication, and Sigmoid
        # The scaling_factor and bias tensors (C,1,1,1) are correctly handled by the kernel logic
        # which indexes their data_ptr based on the channel index.
        return self.fused_op(x, self.scaling_factor, self.bias)