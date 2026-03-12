import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

max_pool1d_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX
#include <cmath>   // For floorf

// Helper function to calculate output length, consistent with PyTorch's MaxPool1d
// Input shape: (N, C, L_in) -> Output shape: (N, C, L_out)
int calculate_output_length(int L_in, int kernel_size, int stride, int padding, int dilation) {
    // PyTorch's calculation for 1D pooling:
    // output_length = floor((input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1
    // Using floorf for float division before casting to int
    return static_cast<int>(std::floor(static_cast<float>(L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / static_cast<float>(stride))) + 1;
}

__global__ void max_pool1d_kernel(
    const float* x,
    float* out,
    long* indices, // Can be nullptr if not returning indices
    int N,
    int C,
    int L_in,
    int L_out,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool return_indices_flag)
{
    // Calculate global index for the current output element
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Check if global_idx is within the total number of output elements
    if (global_idx < N * C * L_out) {
        // Map global_idx to (n, c, l_out) coordinates
        int n = global_idx / (C * L_out); // Batch dimension
        int c = (global_idx / L_out) % C; // Channel dimension
        int l_out = global_idx % L_out;   // Output sequence length dimension

        float max_val = -FLT_MAX; // Initialize with smallest possible float value
        long max_idx_in_input = -1; // Initialize index for the max value in the input window

        // Calculate the starting position in the input tensor for the current pooling window
        int l_start = l_out * stride - padding;

        // Iterate over the kernel elements for the current window
        for (int k = 0; k < kernel_size; ++k) {
            int current_l_in = l_start + k * dilation;

            // Check if the current input position is within the bounds of the input tensor
            if (current_l_in >= 0 && current_l_in < L_in) {
                // Calculate the flattened index for the input tensor
                float current_val = x[static_cast<long>(n) * C * L_in + static_cast<long>(c) * L_in + current_l_in];

                // Update max_val and max_idx_in_input if a larger value is found
                if (current_val > max_val) {
                    max_val = current_val;
                    max_idx_in_input = current_l_in;
                }
            }
        }

        // Store the maximum value in the output tensor
        out[static_cast<long>(n) * C * L_out + static_cast<long>(c) * L_out + l_out] = max_val;

        // If indices are requested, store the index of the maximum value
        if (return_indices_flag) {
            indices[static_cast<long>(n) * C * L_out + static_cast<long>(c) * L_out + l_out] = max_idx_in_input;
        }
    }
}

// C++ wrapper function for PyTorch that handles tensor creation and kernel launch
std::vector<torch::Tensor> max_pool1d_hip(
    torch::Tensor x,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool return_indices_flag)
{
    // Ensure input tensor is on the CUDA device and is contiguous
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA device.");
    x = x.contiguous();

    // Get input dimensions
    int N = x.size(0);
    int C = x.size(1);
    int L_in = x.size(2);

    // Calculate output length using the helper function
    int L_out = calculate_output_length(L_in, kernel_size, stride, padding, dilation);

    // Create output tensors
    torch::Tensor out = torch::empty({N, C, L_out}, x.options());
    torch::Tensor indices;

    if (return_indices_flag) {
        // Indices tensor has the same shape as output, but with long data type
        indices = torch::empty({N, C, L_out}, x.options().dtype(torch::kLong));
    }

    // Get raw pointers to tensor data
    const float* x_ptr = x.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    // Pass nullptr if indices are not requested
    long* indices_ptr = return_indices_flag ? indices.data_ptr<long>() : nullptr;

    // Define kernel launch parameters
    const int block_size = 256; // A common block size for GPUs
    const int total_elements = N * C * L_out;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    hipLaunchKernelGGL(max_pool1d_kernel,
                       dim3(num_blocks),
                       dim3(block_size),
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       x_ptr,
                       out_ptr,
                       indices_ptr,
                       N,
                       C,
                       L_in,
                       L_out,
                       kernel_size,
                       stride,
                       padding,
                       dilation,
                       return_indices_flag);

    // Return results as a vector of tensors
    if (return_indices_flag) {
        return {out, indices};
    } else {
        return {out};
    }
}
"""

# Load the HIP kernel and its C++ wrapper function
max_pool1d_hip_module = load_inline(
    name="max_pool1d_hip_extension",
    cpp_sources=max_pool1d_cpp_source,
    functions=["max_pool1d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs Max Pooling 1D using a custom HIP kernel.
    """
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        # If stride is None, it defaults to kernel_size as per PyTorch MaxPool1d behavior
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices
        # Store the loaded HIP function reference
        self._max_pool1d_hip_func = max_pool1d_hip_module.max_pool1d_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Max Pooling 1D to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features, sequence_length).

        Returns:
            torch.Tensor: Output tensor with Max Pooling 1D applied, shape (batch_size, num_features, output_sequence_length).
                          If return_indices is True, returns a tuple (output, indices).
        """
        # Ensure input tensor is on the CUDA device for HIP kernel execution
        if not x.is_cuda:
            x = x.cuda()

        # Call the custom HIP pooling function
        results = self._max_pool1d_hip_func(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.return_indices
        )

        # Unpack results based on whether indices were requested
        if self.return_indices:
            return results[0], results[1] # Return output tensor and indices tensor
        else:
            return results[0] # Return only the output tensor