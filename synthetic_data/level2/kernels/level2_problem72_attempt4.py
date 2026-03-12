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

// Fused kernel for performing two consecutive AvgPool3d(kernel_size=2, stride=2) operations.
// This is equivalent to a single AvgPool3d(kernel_size=4, stride=4) when dimensions are
// appropriately handled. Each thread computes one output element.
__global__ void fused_avg_pool_kernel(const float* input_ptr, float* output_ptr,
                                      int N, int C, int D_in, int H_in, int W_in,
                                      int D_out, int H_out, int W_out) {
    long long total_output_elements = (long long)N * C * D_out * H_out * W_out;
    // Calculate the global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_output_elements) {
        // Decompose the linear output index 'idx' into its NCDHW components
        long long temp_idx = idx;
        int w_out = temp_idx % W_out;
        temp_idx /= W_out;
        int h_out = temp_idx % H_out;
        temp_idx /= H_out;
        int d_out = temp_idx % D_out;
        temp_idx /= D_out;
        int c = temp_idx % C;
        temp_idx /= C;
        int n = temp_idx;

        float sum = 0.0f;
        int pool_size = 4; // Fused kernel size is 4 (since 2*2)
        int pool_volume = pool_size * pool_size * pool_size; // 4*4*4 = 64

        // Calculate the starting indices in the input tensor for the current 4x4x4 pooling window
        // For AvgPool3d with kernel_size=stride, output_dim = floor(input_dim / stride).
        // The start index for a window is simply output_idx * stride.
        int d_start = d_out * pool_size;
        int h_start = h_out * pool_size;
        int w_start = w_out * pool_size;

        // Iterate over the 4x4x4 window in the input tensor to sum its elements
        for (int d = 0; d < pool_size; ++d) {
            for (int h = 0; h < pool_size; ++h) {
                for (int w = 0; w < pool_size; ++w) {
                    // Calculate the linear index for the input element (NCDHW layout)
                    // We need to ensure that the access is within bounds of the input tensor.
                    // PyTorch's AvgPool3d with padding=0 (default) effectively truncates
                    // the input for the last window if it's smaller than kernel_size.
                    // However, for kernel_size=stride, the window always fits if input_dim >= stride.
                    // Since D_out, H_out, W_out are calculated as floor(D_in/4), etc.,
                    // d_start + d will always be < D_in.
                    long long input_linear_idx = (long long)n * C * D_in * H_in * W_in +
                                                 (long long)c * D_in * H_in * W_in +
                                                 (long long)(d_start + d) * H_in * W_in +
                                                 (long long)(h_start + h) * W_in +
                                                 (long long)(w_start + w);
                    sum += input_ptr[input_linear_idx];
                }
            }
        }
        // Store the average in the output tensor
        output_ptr[idx] = sum / pool_volume;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_avg_pool_hip(torch::Tensor input) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // FIX: Removed strict divisibility checks.
    // For AvgPool3d(kernel_size=K, stride=S, padding=0), the output dimension is
    // floor((input_dim - K) / S) + 1.
    // When K=S, this simplifies to floor(input_dim / S).
    // For two consecutive AvgPool3d(k=2, s=2), the effective operation is
    // AvgPool3d(k=4, s=4) (when padding=0), and its output dimensions are
    // floor(input_dim / 4). Integer division `input_dim / 4` correctly implements this.
    // The previous checks `D_in % 4 == 0` were overly strict as PyTorch's AvgPool3d
    // handles non-divisible dimensions correctly by effectively taking `floor`.
    int D_out = D_in / 4; // Integer division correctly calculates floor(D_in / 4)
    int H_out = H_in / 4; // Integer division correctly calculates floor(H_in / 4)
    int W_out = W_in / 4; // Integer division correctly calculates floor(W_in / 4)

    // Create an empty output tensor on the GPU with the calculated shape and data type
    torch::Tensor output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    // Calculate kernel launch parameters
    long long total_output_elements = (long long)N * C * D_out * H_out * W_out;
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_output_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_avg_pool_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        N, C, D_in, H_in, W_in,      // Input dimensions
        D_out, H_out, W_out          // Output dimensions
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_avg_pool_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_avg_pool_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution,
    Batch Normalization, and then fuses two consecutive AvgPool3d layers
    into a single custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        # Initialize the batch normalization layer and move it to the GPU
        self.batch_norm = nn.BatchNorm3d(out_channels).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_avg_pool_op = fused_ops.fused_avg_pool_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        # Perform batch normalization
        x = self.batch_norm(x)

        # Call the fused HIP kernel to replace the two AvgPool3d layers
        # This replaces: x = self.avg_pool1(x) and x = self.avg_pool2(x)
        return self.fused_avg_pool_op(x)