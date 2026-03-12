import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

maxpool2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <limits> // For std::numeric_limits

__global__ void maxpool2d_kernel(
    const float* in_ptr,
    float* out_ptr,
    long N, long C, long H_in, long W_in,
    long H_out, long W_out,
    int kernel_size, int stride, int padding, int dilation) {

    long idx = blockIdx.x * blockDim.x + threadIdx.x;

    long total_output_elements = N * C * H_out * W_out;

    if (idx < total_output_elements) {
        // Decompose idx into N, C, H_out, W_out
        long w_out = idx % W_out;
        long h_out = (idx / W_out) % H_out;
        long c = (idx / (W_out * H_out)) % C;
        long n = idx / (W_out * H_out * C);

        float max_val = std::numeric_limits<float>::lowest(); // Initialize with negative infinity

        // Calculate input window start
        long h_start = h_out * stride - padding;
        long w_start = w_out * stride - padding;

        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                long h_in = h_start + kh * dilation;
                long w_in = w_start + kw * dilation;

                // Check bounds for input
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    // Calculate linear index for input (NCHW format)
                    long in_idx = n * (C * H_in * W_in) + c * (H_in * W_in) + h_in * W_in + w_in;
                    float val = in_ptr[in_idx];
                    if (val > max_val) {
                        max_val = val;
                    }
                }
            }
        }
        // Calculate linear index for output (NCHW format)
        long out_idx = n * (C * H_out * W_out) + c * (H_out * W_out) + h_out * W_out + w_out;
        out_ptr[out_idx] = max_val;
    }
}

torch::Tensor maxpool2d_hip(
    torch::Tensor input,
    int kernel_size, int stride, int padding, int dilation) {

    // Ensure input is float and on CUDA (HIP)
    input = input.to(torch::kFloat);
    if (!input.is_cuda()) {
        input = input.cuda();
    }

    // Get input dimensions
    long N = input.size(0);
    long C = input.size(1);
    long H_in = input.size(2);
    long W_in = input.size(3);

    // Calculate output dimensions based on PyTorch's MaxPool2d formula
    // L_out = floor((L_in + 2*padding - dilation*(kernel_size-1) - 1)/stride) + 1
    long H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    long W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    // Create output tensor with the same options as input
    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    // Kernel launch parameters
    long total_output_elements = N * C * H_out * W_out;
    const int block_size = 256; // A common block size; can be tuned for performance
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    maxpool2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_size, stride, padding, dilation);

    // Synchronize and check for errors (optional, but good for debugging)
    // hipGetLastError() is implicitly called by PyTorch's ATen backend for kernel launches
    // For explicit check: hipError_t err = hipGetLastError(); if (err != hipSuccess) { /* handle error */ }

    return output;
}
"""

maxpool2d_custom = load_inline(
    name="maxpool2d_custom",
    cpp_sources=maxpool2d_cpp_source,
    functions=["maxpool2d_hip"],
    verbose=True, # Set to False for less verbose output during compilation
)

class ModelNew(nn.Module):
    """
    Optimized model that performs Max Pooling 2D using a custom HIP kernel.
    """
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        """
        Initializes the custom Max Pooling 2D layer parameters.

        Args:
            kernel_size (int): Size of the pooling window.
            stride (int): Stride of the pooling window.
            padding (int): Padding to be applied before pooling.
            dilation (int): Spacing between kernel elements.
        """
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        # The custom HIP function will be called directly in forward
        self.maxpool2d_hip_op = maxpool2d_custom.maxpool2d_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies custom HIP Max Pooling 2D to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width).

        Returns:
            torch.Tensor: Output tensor after Max Pooling 2D, shape (batch_size, channels, pooled_height, pooled_width).
        """
        return self.maxpool2d_hip_op(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation
        )