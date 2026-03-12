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
#include <cmath>             // For basic math functions, though not strictly needed for this kernel

// Fused kernel for element-wise operations:
// 1. x = conv_out + bias
// 2. x = x + conv_out (equivalent to x = (conv_out + bias) + conv_out)
// 3. x = x * conv_out (equivalent to x = ((conv_out + bias) + conv_out) * conv_out)
// 4. x = x + conv_out (equivalent to x = (((conv_out + bias) + conv_out) * conv_out) + conv_out)
// where conv_out is the initial input to this kernel (the output of the transposed convolution).
__global__ void fused_post_conv_transpose_kernel(const float* conv_out_ptr, const float* bias_ptr, float* output_ptr,
                                                 int N, int C, int D, int H, int W) {
    long long total_elements = (long long)N * C * D * H * W;
    // Calculate the global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCDHW tensor, the index 'idx' corresponds to:
        // n * (C*D*H*W) + c * (D*H*W) + d * (H*W) + h * W + w
        // So, c = (idx / (D*H*W)) % C;
        int c_idx = (idx / ((long long)D * H * W)) % C;

        float conv_out_val = conv_out_ptr[idx];
        // Bias is (C, 1, 1, 1), so it's indexed only by channel
        float bias_val = bias_ptr[c_idx]; 

        // Let A = conv_out_val (which is 'original_x' in the PyTorch reference)
        // Let B = bias_val
        // The sequence of operations simplifies to:
        // 1. x = A + B
        // 2. x = x + A  =>  x = (A + B) + A  =>  x = 2A + B
        // 3. x = x * A  =>  x = (2A + B) * A  =>  x = 2A^2 + BA
        // 4. x = x + A  =>  x = (2A^2 + BA) + A

        float current_x = conv_out_val; // Initialize with A

        // Step 1: x = A + B
        current_x = current_x + bias_val;
        
        // Step 2: x = x + A
        current_x = current_x + conv_out_val;
        
        // Step 3: x = x * A
        current_x = current_x * conv_out_val;
        
        // Step 4: x = x + A
        current_x = current_x + conv_out_val;
        
        output_ptr[idx] = current_x;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_post_conv_transpose_hip(torch::Tensor conv_out, torch::Tensor bias) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(conv_out.is_cuda(), "Input tensor 'conv_out' must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on GPU");
    TORCH_CHECK(conv_out.is_floating_point(), "Input tensor 'conv_out' must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias tensor must be a floating-point type");
    TORCH_CHECK(conv_out.dtype() == torch::kFloat32, "Input tensor 'conv_out' must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias tensor must be float32");

    // Ensure input tensor is 5D (N, C, D, H, W)
    TORCH_CHECK(conv_out.dim() == 5, "Input tensor 'conv_out' must be 5-dimensional (N, C, D, H, W)");
    // Ensure bias tensor is 4D (C, 1, 1, 1) and its channel dimension matches input's channel dimension
    TORCH_CHECK(bias.dim() == 4, "Bias tensor must be 4-dimensional (C, 1, 1, 1)");
    TORCH_CHECK(bias.size(0) == conv_out.size(1), "Bias channels must match input channels");
    TORCH_CHECK(bias.size(1) == 1 && bias.size(2) == 1 && bias.size(3) == 1, "Bias spatial dimensions must be 1x1x1 for broadcasting");

    // Get dimensions of the input tensor
    int N = conv_out.size(0);
    int C = conv_out.size(1);
    int D = conv_out.size(2);
    int H = conv_out.size(3);
    int W = conv_out.size(4);

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(conv_out);

    // Calculate kernel launch parameters
    long long total_elements = (long long)N * C * D * H * W;
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_post_conv_transpose_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(),     // Pointer to conv_transpose output data (acts as 'original_x')
        bias.data_ptr<float>(),         // Pointer to bias data (indexed by channel)
        output.data_ptr<float>(),       // Pointer to output data
        N, C, D, H, W                   // Dimensions passed to the kernel
    );

    // Optional: Synchronize to catch potential errors from kernel launch (for debugging)
    // hipError_t err = hipGetLastError();
    // TORCH_CHECK(err == hipSuccess, "HIP error: %s", hipGetErrorString(err));

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_post_conv_transpose_ops = load_inline(
    name="fused_post_conv_transpose_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_post_conv_transpose_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, then a fused
    set of element-wise residual additions and multiplication using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_op = fused_post_conv_transpose_ops.fused_post_conv_transpose_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        # In a typical PyTorch workflow, the input x would already be on the correct device.
        # Adding .cuda() here ensures it for standalone testing, but might be redundant
        # if the input is already handled by a DataLoader or prior operations on GPU.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x_conv = self.conv_transpose(x)

        # Call the fused HIP kernel for the remaining operations:
        # x = x_conv + self.bias
        # x = x + x_conv
        # x = x * x_conv
        # x = x + x_conv
        # The x_conv tensor serves as the 'original_x' in the reference PyTorch code,
        # avoiding the need for an explicit clone().detach() and memory allocation.
        # The bias tensor (C,1,1,1) is correctly handled by the kernel logic
        # which indexes its data_ptr based on the channel index.
        return self.fused_op(x_conv, self.bias)