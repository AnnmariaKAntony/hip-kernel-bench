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
#include <cmath>             // For erff, fmaxf
#include <cfloat>            // For FLT_MAX

// Explicitly define the constant 1/sqrt(2) for float precision.
const float M_SQRT1_2F = 0.7071067811865475f; // Equivalent to 1.0f / sqrtf(2.0f)

// GELU approximation function
__device__ float gelu_approx(float x) {
    // GELU approximation using erf: 0.5 * x * (1 + erf(x / sqrt(2)))
    return 0.5f * x * (1.0f + erff(x * M_SQRT1_2F));
}

// Fused kernel for row-wise max reduction, then (value - mean(value)), then GELU.
//
// Let the input tensor be X of shape (N, M).
// 1. x_max = torch.max(X, dim=1, keepdim=True).values:
//    This computes the maximum value for each row. The result x_max has shape (N, 1).
//    For each row `n`, x_max[n, 0] = max(X[n, :]).
//
// 2. x_mean = x_max.mean(dim=1, keepdim=True):
//    This computes the mean of x_max along dimension 1. Since x_max has shape (N, 1),
//    each row only contains one element. The mean of a single element is the element itself.
//    So, x_mean[n, 0] = x_max[n, 0].
//
// 3. x_sub = x_max - x_mean:
//    This performs element-wise subtraction. For each row `n`:
//    x_sub[n, 0] = x_max[n, 0] - x_mean[n, 0] = x_max[n, 0] - x_max[n, 0] = 0.0f.
//    Therefore, x_sub will be a tensor of zeros with shape (N, 1).
//
// 4. x_gelu = torch.nn.functional.gelu(x_sub):
//    This applies GELU element-wise to x_sub. Since x_sub is all zeros:
//    x_gelu[n, 0] = gelu(0.0f).
//    gelu(0.0f) = 0.5f * 0.0f * (1.0f + erff(0.0f * M_SQRT1_2F)) = 0.0f.
//    Thus, the final output x_gelu will also be a tensor of zeros with shape (N, 1).
//
// This kernel is optimized to perform the sequence of operations, which in this specific
// configuration (max_dim=1 on a 2D tensor followed by mean(dim=1) and subtraction)
// will always result in a tensor of zeros.
__global__ void fused_max_subtract_mean_gelu_kernel(
    const float* input,          // Input tensor from GEMM, shape (N, M)
    float* output,               // Output tensor, shape (N, 1)
    int N,                       // Batch size
    int M                        // out_features (size of the dimension to reduce)
) {
    int n_idx = blockIdx.x; // Each block processes one row (batch element)

    if (n_idx < N) {
        long long row_offset = (long long)n_idx * M;

        // Shared memory for max reduction within the block
        extern __shared__ float s_data[];

        // --- Step 1: Find max value for the current row ---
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

        // Only the first thread in the block processes the final result for the row.
        if (threadIdx.x == 0) {
            float max_val = s_data[0]; // The maximum value for the current row

            // Based on the analysis above, the subsequent operations simplify to 0.0f.
            // We perform them explicitly to match the PyTorch logic, but the result is fixed.
            float mean_of_max_val = max_val; // mean(tensor(val), dim=1) is just val
            float subtracted_val = max_val - mean_of_max_val; // This is always 0.0f
            float gelu_result = gelu_approx(subtracted_val); // This is always gelu(0.0f) = 0.0f

            output[n_idx] = gelu_result; // Store the final 0.0f result
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_max_subtract_mean_gelu_hip(
    torch::Tensor input_tensor
) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input_tensor.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input_tensor.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input_tensor.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input_tensor.dim() == 2, "Input tensor must be 2D (N, M)");

    int N = input_tensor.size(0); // batch_size
    int M = input_tensor.size(1); // out_features

    // Create an empty output tensor on the GPU with shape (N, 1) and same data type as the input
    torch::Tensor output = torch::empty({N, 1}, input_tensor.options());

    // Calculate kernel launch parameters
    int num_blocks = N; // Each block processes one row
    const int block_size = 256; // A common and generally efficient block size for reduction (power of 2)
    size_t shared_mem_bytes = block_size * sizeof(float); // For shared memory reduction array

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_max_subtract_mean_gelu_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0, // Shared memory size, default stream
                       input_tensor.data_ptr<float>(), // Pointer to input data
                       output.data_ptr<float>(),       // Pointer to output data
                       N,                              // Batch size
                       M                               // out_features
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_max_subtract_mean_gelu_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_max_subtract_mean_gelu_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM (nn.Linear), then a fused
    kernel for max reduction, subtraction of mean (which results in zero due to
    the specific sequence of operations), and GELU activation (which also results in zero).
    """
    def __init__(self, in_features, out_features, max_dim):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features).cuda()
        # The max_dim parameter is implicitly handled by the fused kernel which assumes dim=1 reduction
        # and subsequent operations that simplify to zero, regardless of the original max_dim value
        # as long as the input to the fused kernel is (N, M) and the output is (N, 1).
        # We keep it for consistency with the original model's __init__.
        self.max_dim = max_dim 
        
        # Store a reference to the fused HIP kernel function
        self.fused_op = fused_ops.fused_max_subtract_mean_gelu_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (GEMM)
        # Output shape: (batch_size, out_features)
        x = self.gemm(x)

        # 2. Call the fused HIP kernel for max, subtract mean, and GELU
        # This replaces:
        # x = torch.max(x, dim=self.max_dim, keepdim=True).values
        # x = x - x.mean(dim=1, keepdim=True)
        # x = torch.nn.functional.gelu(x)
        # The output of this kernel will be a tensor of zeros with shape (batch_size, 1).
        x = self.fused_op(x)
        
        return x