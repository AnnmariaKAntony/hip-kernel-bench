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
#include <cmath>             // For fmaxf
#include <float.h>           // For -FLT_MAX

// Fused kernel for MaxPool1d (with stride=kernel_size), Sum along dimension 1, and Scaling.
// Input: (N, M) tensor.
// Output: (N,) tensor.
// Each block processes one row (batch element) and performs the following sequence:
// 1. MaxPool1d on the row (length M), with kernel_size and stride=kernel_size (PyTorch default).
//    The input `x.unsqueeze(1)` and `squeeze(1)` effectively means MaxPool1d operates on a 1D tensor of length M.
// 2. Sums the results of the max pooling along the processed dimension.
// 3. Multiplies the sum by a scale_factor.
__global__ void fused_maxpool_sum_scale_kernel(const float* input, float* output,
                                                int N, int M, int kernel_size, float scale_factor) {
    int n_idx = blockIdx.x; // Batch index (row index)

    if (n_idx < N) {
        // Offset to the start of the current row in global memory
        long long row_offset = (long long)n_idx * M;

        // Dynamically allocated shared memory for thread-local partial sums and block-wide reduction.
        // Its size is blockDim.x * sizeof(float).
        extern __shared__ float s_data[];

        float thread_partial_sum_of_maxes = 0.0f;

        // Calculate the number of max-pooled elements per row.
        // For MaxPool1d with stride=kernel_size (PyTorch default), the output length is floor(M / kernel_size).
        int M_pooled = M / kernel_size; // Integer division correctly handles floor()

        // Each thread processes multiple max-pooling windows and sums their maximums.
        for (int i = threadIdx.x; i < M_pooled; i += blockDim.x) {
            // 'i' is the index of the current max-pooling window.
            int start_idx_in_row = i * kernel_size;
            float current_max = -FLT_MAX; // Initialize with a very small float value

            // Find the maximum value within the current window
            // [start_idx_in_row, start_idx_in_row + kernel_size - 1]
            for (int k = 0; k < kernel_size; ++k) {
                current_max = fmaxf(current_max, input[row_offset + start_idx_in_row + k]);
            }
            thread_partial_sum_of_maxes += current_max;
        }

        // Store the thread's partial sum of maxes in shared memory
        s_data[threadIdx.x] = thread_partial_sum_of_maxes;
        __syncthreads(); // Ensure all threads have written their partial sums to shared memory

        // Perform parallel reduction in shared memory to sum up all partial sums for the row.
        // This reduction assumes blockDim.x is a power of 2 for optimal performance.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads(); // Synchronize after each step of reduction
        }

        // Only the first thread in the block writes the final result for the row to global memory.
        if (threadIdx.x == 0) {
            output[n_idx] = s_data[0] * scale_factor;
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_maxpool_sum_scale_hip(torch::Tensor input, int kernel_size, float scale_factor) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2-dimensional (N, M)");
    TORCH_CHECK(kernel_size > 0, "kernel_size must be greater than 0");
    TORCH_CHECK(input.size(1) >= kernel_size, "Input dimension M must be greater than or equal to kernel_size for MaxPool1d");

    // Get dimensions of the input tensor
    int N = input.size(0); // batch_size
    int M = input.size(1); // out_features

    // Create an empty output tensor on the GPU with shape (N,)
    torch::Tensor output = torch::empty({N}, input.options());

    // Calculate kernel launch parameters.
    // Each block processes one row, so the number of blocks equals N.
    int num_blocks = N;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // CRITICAL RULE 3: <<<blocks, threads, shared_mem_size, stream>>> launch syntax
    hipLaunchKernelGGL(fused_maxpool_sum_scale_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0, // 0 for default stream
                       input.data_ptr<float>(),     // Pointer to input data (N, M)
                       output.data_ptr<float>(),    // Pointer to output data (N,)
                       N, M,                        // Dimensions passed to the kernel
                       kernel_size,                 // Kernel size for MaxPool1d
                       scale_factor                 // Scaling factor
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_maxpool_sum_scale_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_maxpool_sum_scale_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (nn.Linear)
    and then a fused MaxPool1d (with stride=kernel_size), Sum, and Scaling
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.matmul = nn.Linear(in_features, out_features).cuda()
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_features).
        """
        # 1. Perform matrix multiplication
        x = self.matmul(x) # Output shape (batch_size, out_features)

        # 2. Call the fused HIP kernel for MaxPool1d, Sum, and Scaling
        # The kernel expects a 2D tensor (N, M), kernel_size, and scale_factor.
        # The output of self.matmul is already (batch_size, out_features), which maps to (N, M).
        x = fused_ops.fused_maxpool_sum_scale_hip(x, self.kernel_size, self.scale_factor)

        return x

# Original PyTorch architecture (for reference, not part of the fix)
class Model(nn.Module):
    """
    Model that performs matrix multiplication, max pooling, sum, and scaling.
    """
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super(Model, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.max_pool = nn.MaxPool1d(kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_features).
        """
        x = self.matmul(x)
        x = self.max_pool(x.unsqueeze(1)).squeeze(1)
        x = torch.sum(x, dim=1)
        x = x * self.scale_factor
        return x

batch_size = 128
in_features = 32768
out_features = 32768
kernel_size = 2
scale_factor = 0.5

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, kernel_size, scale_factor]