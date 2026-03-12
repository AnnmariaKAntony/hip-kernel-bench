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
#include <cmath>             // For expf, logf, fmaxf
#include <cfloat>            // For FLT_MAX

// Kernel for element-wise Sigmoid activation
// Input: flat array of floats, Output: flat array of floats, total_elements: total number of elements
__global__ void fused_sigmoid_kernel(const float* input, float* output, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // Calculate global index
    if (idx < total_elements) {
        // Apply sigmoid function: 1 / (1 + e^(-x))
        output[idx] = 1.0f / (1.0f + expf(-input[idx]));
    }
}

// PyTorch wrapper for fused_sigmoid_kernel
torch::Tensor fused_sigmoid_hip(torch::Tensor input) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");

    // Get total number of elements
    int total_elements = input.numel();
    // Create an empty output tensor on the GPU with the same shape and type as input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_sigmoid_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // No shared memory, default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       output.data_ptr<float>(),    // Pointer to output data
                       total_elements               // Total number of elements to process
    );

    return output;
}

// Kernel for row-wise LogSumExp reduction (log(sum(exp(x))))
// Input: 2D tensor (N, M), Output: 1D tensor (N)
// Each block processes one row and uses shared memory for reduction.
__global__ void fused_logsumexp_kernel(const float* input, float* output, int N, int M) {
    int n_idx = blockIdx.x; // Batch index (row index)

    if (n_idx < N) {
        long long row_offset = (long long)n_idx * M;

        // Shared memory for max reduction and sum reduction within the block
        // The size is passed dynamically during kernel launch.
        extern __shared__ float s_data[]; 

        // --- Pass 1: Find max value for numerical stability ---
        // Initialize thread_max_val with the smallest possible float value
        float thread_max_val = -FLT_MAX; 
        for (int m_idx = threadIdx.x; m_idx < M; m_idx += blockDim.x) {
            thread_max_val = fmaxf(thread_max_val, input[row_offset + m_idx]);
        }

        s_data[threadIdx.x] = thread_max_val;
        __syncthreads(); // Ensure all partial maxes are written to shared memory

        // Perform parallel reduction in shared memory to find the maximum for the row.
        // This reduction assumes blockDim.x is a power of 2 for optimal performance.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] = fmaxf(s_data[threadIdx.x], s_data[threadIdx.x + s]);
            }
            __syncthreads(); // Synchronize after each step of reduction
        }

        float max_val = s_data[0]; // The maximum value for the current row (available to all threads)

        // --- Pass 2: Calculate sum of exponentials (with max subtraction for stability) ---
        float thread_sum_exp = 0.0f;
        for (int m_idx = threadIdx.x; m_idx < M; m_idx += blockDim.x) {
            thread_sum_exp += expf(input[row_offset + m_idx] - max_val);
        }

        s_data[threadIdx.x] = thread_sum_exp; // Reuse shared memory for sum reduction
        __syncthreads(); // Ensure all partial sums are written to shared memory

        // Perform parallel reduction in shared memory to get the total sum of exponentials.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads(); // Synchronize after each step of reduction
        }

        // Final result: log(sum_exp) + max_val
        // Only the first thread in the block writes the final result to global memory.
        if (threadIdx.x == 0) {
            output[n_idx] = logf(s_data[0]) + max_val;
        }
    }
}

// PyTorch wrapper for fused_logsumexp_kernel
torch::Tensor fused_logsumexp_hip(torch::Tensor input) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2-dimensional (N, M)");

    // Get dimensions of the input tensor
    int N = input.size(0); // batch_size
    int M = input.size(1); // features/output_size

    // Create an empty output tensor on the GPU with shape (N)
    torch::Tensor output = torch::empty({N}, input.options());

    // Calculate kernel launch parameters.
    // Each block processes one row, so the number of blocks equals N.
    int num_blocks = N;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)

    // Dynamically allocated shared memory size per block for the reduction array
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_logsumexp_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0, // Shared memory, default stream
                       input.data_ptr<float>(),     // Pointer to input data (N, M)
                       output.data_ptr<float>(),    // Pointer to output data (N)
                       N, M                         // Dimensions passed to the kernel
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_sigmoid_logsumexp_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_sigmoid_hip", "fused_logsumexp_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs two matrix multiplications (nn.Linear),
    and replaces torch.sigmoid and torch.logsumexp with custom HIP kernels
    for improved performance on AMD GPUs.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        # Initialize the linear layers and move them to the GPU
        self.linear1 = nn.Linear(input_size, hidden_size).cuda()
        self.linear2 = nn.Linear(hidden_size, output_size).cuda()
        # Store references to the fused HIP kernel functions
        self.fused_sigmoid_op = fused_ops.fused_sigmoid_hip
        self.fused_logsumexp_op = fused_ops.fused_logsumexp_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. First Linear layer
        x = self.linear1(x)

        # 2. Fused Sigmoid activation using custom HIP kernel
        x = self.fused_sigmoid_op(x)

        # 3. Second Linear layer
        x = self.linear2(x)

        # 4. Fused LogSumExp reduction using custom HIP kernel
        x = self.fused_logsumexp_op(x)
        
        return x