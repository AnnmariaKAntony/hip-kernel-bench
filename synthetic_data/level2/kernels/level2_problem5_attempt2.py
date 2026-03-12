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
#include <cmath>             // For tanhf, which is a standard C++ math function, mapped to device function by hipcc

// Fused kernel for bias subtraction and tanh activation
// This kernel takes the output of a transposed convolution (N, C, H, W),
// a bias tensor (C, 1, 1), subtracts the bias per channel, and then applies
// the tanh activation, all in a single pass.
__global__ void fused_sub_bias_tanh_kernel(const float* input, const float* bias, float* output,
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

        float val = input[idx];
        
        // 1. Subtract bias
        val = val - bias[c_idx];
        
        // 2. Apply tanh activation
        val = tanhf(val); // Use tanhf for float
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_sub_bias_tanh_hip(torch::Tensor input, torch::Tensor bias) {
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
    fused_sub_bias_tanh_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        bias.data_ptr<float>(),      // Pointer to bias data (indexed by channel)
        output.data_ptr<float>(),    // Pointer to output data
        N, C, H, W                   // Dimensions passed to the kernel
    );

    // Optional: Synchronize to catch potential errors from kernel launch (for debugging)
    // hipError_t err = hipGetLastError();
    // TORCH_CHECK(err == hipSuccess, "HIP error: %s", hipGetErrorString(err));

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_sub_bias_tanh_ops = load_inline(
    name="fused_sub_bias_tanh_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_sub_bias_tanh_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a transposed convolution, then a fused
    bias subtraction and tanh activation using a custom HIP kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        # In a typical PyTorch workflow, the input x would already be on the correct device.
        # Adding .cuda() here ensures it for standalone testing, but might be redundant
        # if the input is already handled by a DataLoader or prior operations on GPU.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for bias subtraction and tanh activation
        # The bias tensor (C,1,1) is correctly handled by the kernel logic
        # which indexes its data_ptr based on the channel index.
        return fused_sub_bias_tanh_ops.fused_sub_bias_tanh_hip(x, self.bias)

def get_inputs():
    batch_size = 32
    in_channels  = 64  
    height = width = 256 
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    in_channels = 64
    out_channels = 64
    kernel_size = 4
    bias_shape = (out_channels, 1, 1)
    return [in_channels, out_channels, kernel_size, bias_shape]