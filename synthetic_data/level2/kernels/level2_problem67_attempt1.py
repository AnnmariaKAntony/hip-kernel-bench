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
#include <cmath>             // For erff, sqrtf

// Helper function for GELU activation (PyTorch's default 'tanh' approximation)
__device__ inline float gelu_activation(float x) {
    // GELU approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
    const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

// Fused kernel for GELU followed by Global Average Pooling
// Input tensor shape: (N, C, H, W)
// Output tensor shape: (N, C)
__global__ void fused_gelu_global_avg_pool_kernel(const float* input, float* output,
                                                   int N, int C, int H, int W) {
    // Each block processes one (N, C) slice (i.e., one channel for one batch item)
    int nc_idx = blockIdx.x; // Global index for N*C pairs
    
    // Calculate N and C indices for the current slice
    int n = nc_idx / C;
    int c = nc_idx % C;

    // Base index for the current (N, C) slice in the input tensor (NCHW format)
    // This points to the first element of the H x W spatial slice for (n, c)
    long long base_input_idx = (long long)n * C * H * W + (long long)c * H * W;

    // Dynamically allocated shared memory for reduction within the block
    // Its size is specified during kernel launch (shared_mem_bytes)
    extern __shared__ float s_sum[]; 

    float thread_partial_sum = 0.0f;
    int total_elements_in_slice = H * W; // Total elements in one spatial slice

    // Each thread processes multiple elements from the current (N, C) slice
    // This loop distributes the work of summing GELU values across H*W elements
    // among the threads in the block.
    for (int i = threadIdx.x; i < total_elements_in_slice; i += blockDim.x) {
        float val = input[base_input_idx + i];
        // Apply GELU activation
        val = gelu_activation(val);
        thread_partial_sum += val;
    }

    // Store thread's partial sum in shared memory
    s_sum[threadIdx.x] = thread_partial_sum;
    __syncthreads(); // Synchronize to ensure all partial sums are written to shared memory

    // Perform parallel reduction in shared memory to get the total sum for the slice
    // This loop assumes blockDim.x is a power of 2 for optimal performance
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    // Only the first thread (threadIdx.x == 0) writes the final result
    if (threadIdx.x == 0) {
        float total_sum_for_slice = s_sum[0];
        float mean_val = total_sum_for_slice / total_elements_in_slice;
        
        // Write the calculated mean to the output tensor.
        // The output tensor has shape (N, C), so its flattened index for (n, c) is n * C + c.
        output[(long long)n * C + c] = mean_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_gelu_global_avg_pool_hip(torch::Tensor input) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4-dimensional (N, C, H, W)");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Output tensor will have shape (N, C) after global average pooling and squeezing.
    // The kernel directly produces this shape.
    torch::Tensor output = torch::empty({N, C}, input.options());

    // Each block processes one (N, C) pair.
    // So, the number of blocks needed is N * C.
    int num_nc_pairs = N * C; 
    const int block_size = 256; // A common and generally efficient block size (power of 2 is good for reduction)
    int num_blocks = num_nc_pairs; // One block per (N, C) slice

    // Dynamically allocated shared memory size per block for the reduction array.
    // It must be large enough to hold block_size floats.
    size_t shared_mem_bytes = block_size * sizeof(float);

    // CRITICAL RULE 3: <<<blocks, threads, shared_mem_size>>> launch syntax
    fused_gelu_global_avg_pool_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data (N, C)
        N, C, H, W                   // Dimensions passed to the kernel
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_gelu_global_avg_pool_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_gelu_global_avg_pool_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused GELU activation
    and global average pooling using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        
        # Store the loaded inline extension for use in forward pass
        self.fused_activations_and_pool = fused_ops

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for GELU and global average pooling.
        # This kernel directly produces the (N, C) output, effectively
        # replacing torch.nn.functional.gelu, adaptive_avg_pool2d(x, 1),
        # and x.squeeze(-1).squeeze(-1).
        x = self.fused_activations_and_pool.fused_gelu_global_avg_pool_hip(x)
        
        return x