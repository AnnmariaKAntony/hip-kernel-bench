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
#include <cmath>             // For expf

// Device function for Sigmoid activation
__device__ float sigmoid_device(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Fused kernel for applying sigmoid to each element and then summing along dimension 1 (columns) for each row.
// Input: (N, M) tensor, Output: (N, 1) tensor.
// Each block processes one row (batch element) and performs a parallel reduction
// using shared memory to compute the sum of sigmoid-activated elements for that row.
__global__ void fused_sigmoid_sum_kernel(const float* input, float* output, int N, int M) {
    // Each block is assigned to process one row (batch element)
    int n_idx = blockIdx.x; // Batch index

    if (n_idx < N) {
        // Each thread calculates a partial sum of sigmoid-activated elements for its assigned elements in the current row.
        float thread_partial_sum = 0.0f;
        for (int m_idx = threadIdx.x; m_idx < M; m_idx += blockDim.x) {
            thread_partial_sum += sigmoid_device(input[n_idx * M + m_idx]);
        }

        // Use shared memory for reduction within the block.
        // The size of this shared memory array is passed via the kernel launch configuration.
        extern __shared__ float s_data[]; 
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

        // Only the first thread in the block writes the final sum to global memory.
        // The output tensor is (N, 1), so the index is simply n_idx.
        if (threadIdx.x == 0) {
            output[n_idx] = s_data[0];
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_sigmoid_sum_hip(torch::Tensor input) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2-dimensional (N, M)");

    // Get dimensions of the input tensor
    int N = input.size(0); // batch_size
    int M = input.size(1); // hidden_size

    // Create an empty output tensor on the GPU with shape (N, 1)
    torch::Tensor output = torch::empty({N, 1}, input.options());

    // Calculate kernel launch parameters.
    // Each block processes one row, so the number of blocks equals N.
    int num_blocks = N;
    // A common and generally efficient block size (power of 2 for reduction)
    // Needs to be at least M if M is small, or M can be larger than block_size.
    // For M=32768, we definitely need multiple passes per thread.
    const int block_size = 256; 

    // Dynamically allocated shared memory size per block for the reduction array
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // CRITICAL RULE 3: <<<blocks, threads, shared_mem_size>>> launch syntax
    hipLaunchKernelGGL(fused_sigmoid_sum_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0, // 0 for default stream
                       input.data_ptr<float>(),     // Pointer to input data (N, M)
                       output.data_ptr<float>(),    // Pointer to output data (N, 1)
                       N, M                         // Dimensions passed to the kernel
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_sigmoid_sum_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_sigmoid_sum_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (nn.Linear)
    and then a fused sigmoid and summation using a custom HIP kernel.
    """
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.linear = nn.Linear(input_size, hidden_size).cuda()
        # Store a reference to the fused HIP kernel function
        self.fused_sigmoid_sum_op = fused_ops.fused_sigmoid_sum_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the linear transformation
        # Output shape: (batch_size, hidden_size)
        x = self.linear(x)

        # Call the fused HIP kernel for sigmoid activation followed by summation along dim=1.
        # Output shape: (batch_size, 1)
        x = self.fused_sigmoid_sum_op(x)
        
        return x