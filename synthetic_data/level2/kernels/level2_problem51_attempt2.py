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
#include <cmath>             // For erff

// FIX: M_SQRT1_2F was not reliably defined across all compilers/standard library versions
// Explicitly define the constant 1/sqrt(2) for float precision.
const float M_SQRT1_2F = 0.7071067811865475f; // Equivalent to 1.0f / sqrtf(2.0f)

// GELU approximation function
__device__ float gelu_approx(float x) {
    // GELU approximation using erf: 0.5 * x * (1 + erf(x / sqrt(2)))
    return 0.5f * x * (1.0f + erff(x * M_SQRT1_2F)); 
}

// Fused kernel for Subtract, GlobalAvgPool, and GELU.
// Each block processes one row (batch element) and performs a parallel reduction
// using shared memory to compute the average of that row after subtraction,
// then applies GELU.
__global__ void fused_subtract_avgpool_gelu_kernel(
    const float* gemm_output,    // Input from nn.Linear, shape (N, M)
    const float* subtract_param, // Subtract parameter, shape (M,)
    float* output,               // Output after GELU, shape (N, 1)
    int N,                       // Batch size
    int M                        // out_features
) {
    int n_idx = blockIdx.x; // Row index (batch element)

    if (n_idx < N) {
        long long row_offset = (long long)n_idx * M;

        // Shared memory for reduction within the block
        extern __shared__ float s_data[]; 

        // Each thread calculates a partial sum for its assigned elements in the current row.
        float thread_partial_sum = 0.0f;
        for (int m_idx = threadIdx.x; m_idx < M; m_idx += blockDim.x) {
            float val = gemm_output[row_offset + m_idx] - subtract_param[m_idx];
            thread_partial_sum += val;
        }

        s_data[threadIdx.x] = thread_partial_sum;
        __syncthreads(); // Ensure all partial sums are written to shared memory

        // Perform parallel reduction in shared memory to get the total row sum.
        // This reduction loop assumes blockDim.x is a power of 2 for optimal performance.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads(); // Synchronize after each step of reduction
        }

        // Only the first thread in the block calculates average, applies GELU, and writes to global memory.
        if (threadIdx.x == 0) {
            float total_sum = s_data[0];
            float avg_val = total_sum / M; // GlobalAvgPool
            output[n_idx] = gelu_approx(avg_val); // GELU
        }
    }
}

// Fused kernel for ResidualAdd, handling broadcasting.
// Adds a (N, 1) tensor to a (N, K) tensor, resulting in a (N, K) tensor.
__global__ void fused_residual_add_broadcast_kernel(
    const float* gelu_output, // Input (N, 1) after GELU
    const float* original_x,  // Original input to forward, shape (N, K)
    float* final_output,      // Output, shape (N, K)
    int N,                    // Batch size
    int K                     // in_features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // Global linear index

    if (idx < N * K) {
        // Map linear index to 2D coordinates (n_idx, k_idx)
        int n_idx = idx / K; // Row index
        // int k_idx = idx % K; // Column index (not strictly needed for access, but good for understanding)

        // gelu_output is (N, 1), so we access gelu_output[n_idx]
        // original_x is (N, K), so we access original_x[n_idx * K + k_idx] which is original_x[idx]
        final_output[idx] = gelu_output[n_idx] + original_x[idx];
    }
}

// PyTorch wrapper for fused_subtract_avgpool_gelu_kernel
torch::Tensor fused_subtract_avgpool_gelu_hip(
    torch::Tensor gemm_output,
    torch::Tensor subtract_param
) {
    TORCH_CHECK(gemm_output.is_cuda(), "gemm_output must be on GPU");
    TORCH_CHECK(subtract_param.is_cuda(), "subtract_param must be on GPU");
    TORCH_CHECK(gemm_output.is_floating_point(), "gemm_output must be floating-point");
    TORCH_CHECK(subtract_param.is_floating_point(), "subtract_param must be floating-point");
    TORCH_CHECK(gemm_output.dtype() == torch::kFloat32, "gemm_output must be float32");
    TORCH_CHECK(subtract_param.dtype() == torch::kFloat32, "subtract_param must be float32");
    TORCH_CHECK(gemm_output.dim() == 2, "gemm_output must be 2D (N, M)");
    TORCH_CHECK(subtract_param.dim() == 1, "subtract_param must be 1D (M)");
    TORCH_CHECK(gemm_output.size(1) == subtract_param.size(0), 
                "Dimension mismatch: gemm_output.size(1) != subtract_param.size(0)");

    int N = gemm_output.size(0); // batch_size
    int M = gemm_output.size(1); // out_features

    torch::Tensor output = torch::empty({N, 1}, gemm_output.options());

    // Each block processes one row.
    int num_blocks = N;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    size_t shared_mem_bytes = block_size * sizeof(float); // For reduction array

    // CRITICAL RULE 3: <<<blocks, threads, shared_mem_size>>> launch syntax
    hipLaunchKernelGGL(fused_subtract_avgpool_gelu_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0, // 0 for default stream
                       gemm_output.data_ptr<float>(),
                       subtract_param.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, M);

    return output;
}

// PyTorch wrapper for fused_residual_add_broadcast_kernel
torch::Tensor fused_residual_add_broadcast_hip(
    torch::Tensor gelu_output,
    torch::Tensor original_x
) {
    TORCH_CHECK(gelu_output.is_cuda(), "gelu_output must be on GPU");
    TORCH_CHECK(original_x.is_cuda(), "original_x must be on GPU");
    TORCH_CHECK(gelu_output.is_floating_point(), "gelu_output must be floating-point");
    TORCH_CHECK(original_x.is_floating_point(), "original_x must be floating-point");
    TORCH_CHECK(gelu_output.dtype() == torch::kFloat32, "gelu_output must be float32");
    TORCH_CHECK(original_x.dtype() == torch::kFloat32, "original_x must be float32");
    TORCH_CHECK(gelu_output.dim() == 2 && gelu_output.size(1) == 1, 
                "gelu_output must be 2D (N, 1)");
    TORCH_CHECK(original_x.dim() == 2, "original_x must be 2D (N, K)");
    TORCH_CHECK(gelu_output.size(0) == original_x.size(0), 
                "Batch size mismatch: gelu_output.size(0) != original_x.size(0)");

    int N = original_x.size(0); // batch_size
    int K = original_x.size(1); // in_features
    int total_elements = N * K;

    torch::Tensor final_output = torch::empty_like(original_x);

    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    hipLaunchKernelGGL(fused_residual_add_broadcast_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // No shared memory needed for this kernel
                       gelu_output.data_ptr<float>(),
                       original_x.data_ptr<float>(),
                       final_output.data_ptr<float>(),
                       N, K);

    return final_output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_ops_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_subtract_avgpool_gelu_hip", "fused_residual_add_broadcast_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a series of operations: Gemm,
    then a fused Subtract+GlobalAvgPool+GELU, and finally a fused ResidualAdd.
    The LogSumExp operation is identified as a no-op on a (N, 1) tensor and is omitted.
    """
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features, bias=bias).cuda()
        # Ensure subtract parameter is on GPU
        self.subtract = nn.Parameter(torch.randn(out_features)).cuda()
        
        # Store references to the fused HIP kernel functions
        self.fused_subtract_avgpool_gelu_op = fused_ops.fused_subtract_avgpool_gelu_hip
        self.fused_residual_add_broadcast_op = fused_ops.fused_residual_add_broadcast_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        original_x = x.clone().detach() # Keep original_x on GPU

        # 1. Gemm (nn.Linear)
        x = self.gemm(x) # Shape: (batch_size, out_features)

        # 2. Fused Subtract, GlobalAvgPool, and GELU
        # This replaces:
        # x = x - self.subtract
        # x = torch.mean(x, dim=1, keepdim=True)
        # x = torch.logsumexp(x, dim=1, keepdim=True) # This is a no-op after mean(dim=1)
        # x = torch.nn.functional.gelu(x)
        x = self.fused_subtract_avgpool_gelu_op(x, self.subtract) # Shape: (batch_size, 1)

        # 3. Fused ResidualAdd
        # This replaces:
        # x = x + original_x
        x = self.fused_residual_add_broadcast_op(x, original_x) # Shape: (batch_size, in_features)

        return x

batch_size = 2048
in_features = 8192
out_features = 8192

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]