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
#include <cmath>             // For erff, sqrtf, fmaxf
#include <float.h>           // For -FLT_MAX

// Helper function for GELU activation (PyTorch's default 'tanh' approximation)
__device__ inline float gelu_activation(float x) {
    // GELU approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
    const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

// Fused kernel for AvgPool1d (with stride=kernel_size), GELU, Scaling, and Max along dimension 1.
// Input: (N, M) tensor.
// Output: (N,) tensor.
// Each block processes one row (batch element) and performs the following sequence:
// 1. AvgPool1d on the row (length M), with kernel_size and stride=kernel_kernel_size (PyTorch default).
// 2. Applies GELU activation to each averaged value.
// 3. Multiplies each GELU output by a scale_factor.
// 4. Finds the maximum of these scaled GELU values for the row.
__global__ void fused_avgpool_gelu_scale_max_kernel(const float* input, float* output,
                                                     int N, int M, int pool_kernel_size, float scale_factor) {
    int n_idx = blockIdx.x; // Batch index (row index)

    if (n_idx < N) {
        // Offset to the start of the current row in global memory
        long long row_offset = (long long)n_idx * M;

        // Dynamically allocated shared memory for thread-local partial maxes and block-wide reduction.
        extern __shared__ float s_data[];

        float thread_max_val = -FLT_MAX; // Initialize with a very small float value

        // Calculate the number of average-pooled elements per row.
        // For AvgPool1d with stride=kernel_size (PyTorch default), the output length is M / kernel_size.
        int M_pooled = M / pool_kernel_size; // Integer division correctly handles floor()

        // Each thread processes multiple avg-pooling windows.
        for (int i = threadIdx.x; i < M_pooled; i += blockDim.x) {
            // 'i' is the index of the current avg-pooling window.
            int start_idx_in_row = i * pool_kernel_size;
            float current_sum_in_window = 0.0f;

            // Sum values within the current window
            // [start_idx_in_row, start_idx_in_row + pool_kernel_size - 1]
            for (int k = 0; k < pool_kernel_size; ++k) {
                current_sum_in_window += input[row_offset + start_idx_in_row + k];
            }
            float avg_val = current_sum_in_window / pool_kernel_size;

            // Apply GELU activation
            float gelu_val = gelu_activation(avg_val);

            // Apply scaling
            float scaled_val = gelu_val * scale_factor;

            // Update thread's maximum value
            thread_max_val = fmaxf(thread_max_val, scaled_val);
        }

        // Store the thread's partial max in shared memory
        s_data[threadIdx.x] = thread_max_val;
        __syncthreads(); // Ensure all threads have written their partial maxes to shared memory

        // Perform parallel reduction in shared memory to find the maximum for the row.
        // This reduction assumes blockDim.x is a power of 2 for optimal performance.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] = fmaxf(s_data[threadIdx.x], s_data[threadIdx.x + s]);
            }
            __syncthreads(); // Synchronize after each step of reduction
        }

        // Only the first thread in the block writes the final result for the row to global memory.
        if (threadIdx.x == 0) {
            output[n_idx] = s_data[0];
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_avgpool_gelu_scale_max_hip(torch::Tensor input, int pool_kernel_size, float scale_factor) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2-dimensional (N, M)");
    TORCH_CHECK(pool_kernel_size > 0, "pool_kernel_size must be greater than 0");
    TORCH_CHECK(input.size(1) >= pool_kernel_size, "Input dimension M must be greater than or equal to pool_kernel_size for AvgPool1d");
    TORCH_CHECK(input.size(1) % pool_kernel_size == 0, "Input dimension M must be divisible by pool_kernel_size for AvgPool1d with default stride");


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
    hipLaunchKernelGGL(fused_avgpool_gelu_scale_max_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0, // 0 for default stream
                       input.data_ptr<float>(),     // Pointer to input data (N, M)
                       output.data_ptr<float>(),    // Pointer to output data (N,)
                       N, M,                        // Dimensions passed to the kernel
                       pool_kernel_size,            // Kernel size for AvgPool1d
                       scale_factor                 // Scaling factor
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_avgpool_gelu_scale_max_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_avgpool_gelu_scale_max_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (nn.Linear)
    and then a fused AvgPool1d (with stride=kernel_size), GELU, Scaling, and Max
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.matmul = nn.Linear(in_features, out_features).cuda()
        self.pool_kernel_size = pool_kernel_size
        self.scale_factor = scale_factor
        # Store a reference to the fused HIP kernel function
        self.fused_op = fused_ops.fused_avgpool_gelu_scale_max_hip

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size,).
        """
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform matrix multiplication
        # Output shape (batch_size, out_features)
        x = self.matmul(x)

        # 2. Call the fused HIP kernel for AvgPool1d, GELU, Scaling, and Max.
        # The kernel expects a 2D tensor (N, M), pool_kernel_size, and scale_factor.
        # The output of self.matmul is already (batch_size, out_features), which maps to (N, M).
        # The kernel directly produces the (batch_size,) output.
        x = self.fused_op(x, self.pool_kernel_size, self.scale_factor)

        return x