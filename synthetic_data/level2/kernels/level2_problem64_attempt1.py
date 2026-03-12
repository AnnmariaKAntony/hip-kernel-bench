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
#include <cmath>             // For expf, logf, fmaxf, erff
#include <cfloat>            // For FLT_MAX

// Explicitly define the constant 1/sqrt(2) for float precision.
const float M_SQRT1_2F = 0.7071067811865475f; // Equivalent to 1.0f / sqrtf(2.0f)

// GELU approximation function
__device__ float gelu_approx(float x) {
    // GELU approximation using erf: 0.5 * x * (1 + erf(x / sqrt(2)))
    return 0.5f * x * (1.0f + erff(x * M_SQRT1_2F));
}

// Kernel for row-wise LogSumExp reduction (log(sum(exp(x))))
// Input: 2D tensor (N, M), Output: 2D tensor (N, 1)
// Each block processes one row and uses shared memory for reduction.
__global__ void fused_logsumexp_kernel(const float* input, float* output, int N, int M) {
    int n_idx = blockIdx.x; // Batch index (row index)

    if (n_idx < N) {
        long long row_offset = (long long)n_idx * M;

        // Shared memory for max reduction and sum reduction within the block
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
            output[n_idx] = logf(s_data[0]) + max_val; // Writes to output[n_idx][0] for (N,1) tensor
        }
    }
}

// PyTorch wrapper for fused_logsumexp_kernel
torch::Tensor fused_logsumexp_hip(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2-dimensional (N, M)");

    int N = input.size(0); // batch_size
    int M = input.size(1); // features/output_size

    // Output shape (N, 1) to match keepdim=True
    torch::Tensor output = torch::empty({N, 1}, input.options());

    int num_blocks = N;
    const int block_size = 256; 
    size_t shared_mem_bytes = block_size * sizeof(float);

    hipLaunchKernelGGL(fused_logsumexp_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0,
                       input.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, M);

    return output;
}

// Fused kernel for two LeakyReLUs and two GELUs on a (N, 1) tensor.
__global__ void fused_leaky_gelu_kernel(const float* input, float* output,
                                        float negative_slope_val, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements) {
        float val = input[idx];

        // LeakyReLU (first)
        val = (val > 0.0f) ? val : val * negative_slope_val;
        // LeakyReLU (second)
        val = (val > 0.0f) ? val : val * negative_slope_val;
        
        // GELU (first)
        val = gelu_approx(val);
        // GELU (second)
        val = gelu_approx(val);
        
        output[idx] = val;
    }
}

// PyTorch wrapper for fused_leaky_gelu_kernel
torch::Tensor fused_leaky_gelu_hip(torch::Tensor input, float negative_slope_val) {
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 2 && input.size(1) == 1, "Input tensor must be 2-dimensional (N, 1)");

    int total_elements = input.numel(); // N * 1 = N
    torch::Tensor output = torch::empty_like(input);

    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    hipLaunchKernelGGL(fused_leaky_gelu_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0,
                       input.data_ptr<float>(),
                       output.data_ptr<float>(),
                       negative_slope_val,
                       total_elements);

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_activations_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_logsumexp_hip", "fused_leaky_gelu_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (Gemm),
    followed by a custom HIP kernel for LogSumExp, and another custom HIP kernel
    fusing two LeakyReLUs and two GELUs.
    """
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.linear = nn.Linear(in_features, out_features, bias=bias).cuda()
        self.negative_slope = 0.01 # Store the negative slope for LeakyReLU

        # Store references to the fused HIP kernel functions
        self.fused_logsumexp_op = fused_ops.fused_logsumexp_hip
        self.fused_leaky_gelu_op = fused_ops.fused_leaky_gelu_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Gemm (nn.Linear)
        x = self.linear(x) # Shape: (batch_size, out_features)

        # 2. LogSumExp using custom HIP kernel
        # This replaces: x = torch.logsumexp(x, dim=1, keepdim=True)
        x = self.fused_logsumexp_op(x) # Shape: (batch_size, 1)

        # 3. Fused LeakyReLU (twice) and GELU (twice) using custom HIP kernel
        # This replaces:
        # x = torch.nn.functional.leaky_relu(x, negative_slope=0.01)
        # x = torch.nn.functional.leaky_relu(x, negative_slope=0.01)
        # x = torch.nn.functional.gelu(x)
        # x = torch.nn.functional.gelu(x)
        x = self.fused_leaky_gelu_op(x, self.negative_slope) # Shape: (batch_size, 1)
        
        return x

batch_size = 1024
in_features = 8192
out_features = 8192

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]