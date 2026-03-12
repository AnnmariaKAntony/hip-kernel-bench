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
#include <cmath>             // For fmaxf
#include <cfloat>            // For FLT_MAX

// Fused kernel for two consecutive MaxPool3d operations (kernel_size=2, stride=2 and kernel_size=3, stride=3)
// followed by a sum reduction along the channel dimension (dim=1, keepdim=True).
// This is effectively a single MaxPool3d(kernel_size=6, stride=6) followed by a channel sum.
// Each thread computes one element of the final output tensor.
__global__ void fused_maxpool_sum_kernel(const float* input_ptr, float* output_ptr,
                                      int N, int C_in, int D_in, int H_in, int W_in,
                                      int D_out, int H_out, int W_out) {
    // Total number of elements in the output tensor (N * 1 * D_out * H_out * W_out)
    long long total_output_elements = (long long)N * D_out * H_out * W_out;
    // Calculate the global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_output_elements) {
        // Decompose the linear output index 'idx' into its N, D_out, H_out, W_out components
        // The output tensor effectively has shape (N, D_out, H_out, W_out) since C_out=1
        long long temp_idx = idx;
        int w_out = temp_idx % W_out;
        temp_idx /= W_out;
        int h_out = temp_idx % H_out;
        temp_idx /= H_out;
        int d_out = temp_idx % D_out;
        temp_idx /= D_out;
        int n = temp_idx;

        float channel_sum = 0.0f;
        // For nn.MaxPool3d(kernel_size=2, stride=2) followed by nn.MaxPool3d(kernel_size=3, stride=3),
        // the effective kernel_size and stride become 2 * 3 = 6.
        const int pool_size = 6; 

        // Iterate over input channels (C_in) to perform MaxPool3d and then sum
        for (int c = 0; c < C_in; ++c) {
            // Calculate the starting indices in the input tensor for the current 6x6x6 pooling window.
            // For MaxPool3d with kernel_size=stride, the start index for a window is simply output_idx * stride.
            int d_start = d_out * pool_size;
            int h_start = h_out * pool_size;
            int w_start = w_out * pool_size;

            float max_val_in_window = -FLT_MAX; // Initialize with smallest possible float value

            // Iterate over the 6x6x6 window in the input tensor to find the maximum element
            for (int dd = 0; dd < pool_size; ++dd) {
                for (int hh = 0; hh < pool_size; ++hh) {
                    for (int ww = 0; ww < pool_size; ++ww) {
                        int current_d = d_start + dd;
                        int current_h = h_start + hh;
                        int current_w = w_start + ww;

                        // No explicit boundary checks are needed here because D_out, H_out, W_out
                        // are calculated using integer division (floor), ensuring the pooling window
                        // always stays within the input tensor boundaries.
                        // However, we must ensure current_d, current_h, current_w are within D_in, H_in, W_in
                        // to avoid out-of-bounds access if the input dimensions are not perfectly divisible.
                        // PyTorch's MaxPool3d implicitly handles this by not pooling beyond boundaries.
                        // For stride=kernel_size, D_out = floor(D_in/kernel_size), so d_start + dd will always be < D_in.
                        // Example: D_in=7, pool_size=6. D_out=1. d_out=0. d_start=0. dd=0..5. current_d=0..5. All < 7.
                        // This logic is sound for stride=kernel_size pooling.

                        // Calculate the linear index for the input element (NCDHW layout)
                        long long input_linear_idx = (long long)n * C_in * D_in * H_in * W_in +
                                                     (long long)c * D_in * H_in * W_in +
                                                     (long long)current_d * H_in * W_in +
                                                     (long long)current_h * W_in +
                                                     (long long)current_w;
                        max_val_in_window = fmaxf(max_val_in_window, input_ptr[input_linear_idx]);
                    }
                }
            }
            channel_sum += max_val_in_window; // Sum the maximum value found in this channel's window
        }
        // Store the final sum of max values for the current output element
        output_ptr[idx] = channel_sum;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_maxpool_sum_hip(torch::Tensor input) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");

    // Get dimensions of the input tensor (output of conv_transpose)
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Calculate output dimensions for the effective MaxPool3d(kernel_size=6, stride=6)
    // PyTorch's MaxPool3d with kernel_size=stride and padding=0 implicitly floors the result:
    // output_dim = floor(input_dim / stride).
    // For two consecutive pools: floor(floor(D_in / 2) / 3) which is equivalent to floor(D_in / 6)
    int D_out = D_in / 6;
    int H_out = H_in / 6;
    int W_out = W_in / 6;

    // Create an empty output tensor on the GPU with the calculated shape and data type.
    // The sum operation reduces the channel dimension to 1, while keeping it.
    torch::Tensor output = torch::empty({N, 1, D_out, H_out, W_out}, input.options());

    // Calculate kernel launch parameters
    long long total_output_elements = (long long)N * D_out * H_out * W_out;
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_output_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_maxpool_sum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data (output of conv_transpose)
        output.data_ptr<float>(),    // Pointer to output data
        N, C_in, D_in, H_in, W_in,   // Input dimensions
        D_out, H_out, W_out          // Output dimensions
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_maxpool_sum_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_maxpool_sum_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution,
    followed by a fused custom HIP kernel for two MaxPool3d operations
    and a sum reduction along the channel dimension.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_maxpool_sum_op = fused_ops.fused_maxpool_sum_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Call the fused HIP kernel to replace the two MaxPool3d layers and the sum operation
        # This replaces:
        # x = self.max_pool1(x)
        # x = self.max_pool2(x)
        # x = torch.sum(x, dim=1, keepdim=True)
        x = self.fused_maxpool_sum_op(x)
        return x