import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code for calculating mean across C, D, H, W dimensions
hip_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs
#include <cmath>             // For basic math functions

// Fused kernel for calculating the mean across C, D, H, W dimensions for each item in the batch.
// Input tensor is NCDHW. Output tensor is N.
__global__ void mean_across_cdhw_kernel(const float* input, float* output,
                                        int N, int C, int D, int H, int W) {
    // Each block processes one batch item 'n'
    int n_idx = blockIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    // Calculate the total number of elements per batch item
    long long spatial_elements_per_batch_item = (long long)C * D * H * W;

    // Calculate the starting index for the current batch item in the input tensor
    long long input_batch_offset = (long long)n_idx * spatial_elements_per_batch_item;

    // Dynamically allocated shared memory for reduction.
    // s_data[0...blockDim.x-1] will be used for reduction sums.
    // The size is passed via the third argument to the kernel launch (shared_mem_bytes).
    extern __shared__ float s_data[]; 

    float thread_partial_sum = 0.0f;
    // Each thread processes multiple elements from the current batch item for summation
    for (long long i = threadIdx.x; i < spatial_elements_per_batch_item; i += blockDim.x) {
        thread_partial_sum += input[input_batch_offset + i];
    }

    // Store thread's partial sum in shared memory
    s_data[threadIdx.x] = thread_partial_sum;
    __syncthreads(); // Synchronize to ensure all partial sums are written to shared memory

    // Perform parallel reduction in shared memory
    // This loop assumes blockDim.x is a power of 2 for optimal performance
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    // Only the first thread (threadIdx.x == 0) calculates the final mean and writes it to global memory
    if (threadIdx.x == 0) {
        output[n_idx] = s_data[0] / spatial_elements_per_batch_item;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor mean_across_cdhw_hip(torch::Tensor input) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Output tensor will have shape (N)
    torch::Tensor output = torch::empty({N}, input.options());

    // Each block processes one batch item. So, num_blocks = N.
    int num_blocks = N; 
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    hipLaunchKernelGGL(mean_across_cdhw_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0, // 0 for default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       output.data_ptr<float>(),    // Pointer to output data
                       N, C, D, H, W                // Dimensions passed to the kernel
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="mean_across_cdhw_extension",
    cpp_sources=hip_kernel_source,
    functions=["mean_across_cdhw_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D convolution, applies Group Normalization,
    and then computes the mean across C, D, H, W dimensions using a custom HIP kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the group normalization layer and move it to the GPU
        self.group_norm = nn.GroupNorm(num_groups, out_channels).cuda()
        
        # Store a reference to the fused HIP operation for mean calculation
        self.mean_across_cdhw_op = fused_ops.mean_across_cdhw_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation
        x = self.conv(x)
        
        # Apply Group Normalization
        x = self.group_norm(x)

        # Call the fused HIP kernel for mean calculation across C, D, H, W dimensions
        # This replaces: x = x.mean(dim=[1, 2, 3, 4])
        x = self.mean_across_cdhw_op(x)
        
        return x