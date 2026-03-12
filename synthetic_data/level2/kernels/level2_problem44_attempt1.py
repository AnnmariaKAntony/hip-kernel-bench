import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code
hip_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs
#include <cmath>             // For basic math functions

// Fused kernel for element-wise multiplication by a scalar and then global average pooling
// This kernel takes an NCHW tensor, multiplies each element by a scalar,
// then calculates the mean across the H and W dimensions for each N, C pair.
// The output tensor will have shape (N, C, 1, 1).
__global__ void fused_multiply_mean_kernel(const float* input, float* output,
                                           int N, int C, int H_in, int W_in,
                                           float multiplier) {
    // Each block processes one (N, C) slice
    // blockIdx.x ranges from 0 to N*C - 1
    int nc_idx = blockIdx.x; // Global index for N*C pairs
    
    // Calculate N and C indices for the current slice
    int n = nc_idx / C;
    int c = nc_idx % C;

    // Base index for the current N, C slice in the input tensor (NCHW format)
    // This points to the first element of the H_in x W_in spatial slice for (n, c)
    long long base_input_idx = (long long)n * C * H_in * W_in + (long long)c * H_in * W_in;

    // Use shared memory for reduction within the block
    // The size of shared memory is passed dynamically during kernel launch
    extern __shared__ float s_sum[]; 

    float thread_partial_sum = 0.0f;
    int total_elements_in_slice = H_in * W_in;

    // Each thread processes multiple elements from the current (N, C) slice
    for (int i = threadIdx.x; i < total_elements_in_slice; i += blockDim.x) {
        float val = input[base_input_idx + i];
        // Apply multiplication
        val = val * multiplier;
        thread_partial_sum += val;
    }

    // Store thread's partial sum in shared memory
    s_sum[threadIdx.x] = thread_partial_sum;
    __syncthreads(); // Synchronize to ensure all partial sums are written to shared memory

    // Perform parallel reduction in shared memory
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
        
        // Write to output tensor (which has shape N, C, 1, 1).
        // Its flattened index for (n, c, 0, 0) is n * C + c.
        output[(long long)n * C + c] = mean_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_multiply_mean_hip(torch::Tensor input, float multiplier) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4-dimensional (N, C, H, W)");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Output tensor will have shape (N, C, 1, 1) as mean is taken over H and W with keepdim=True
    torch::Tensor output = torch::empty({N, C, 1, 1}, input.options());

    // Each block processes one (N, C) pair. So, num_blocks = N * C.
    int num_nc_pairs = N * C; 
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    int num_blocks = num_nc_pairs; 

    // Dynamically allocated shared memory size per block for the reduction array
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // CRITICAL RULE 3: <<<blocks, threads, shared_mem_size>>> launch syntax
    fused_multiply_mean_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data (N, C, 1, 1)
        N, C, H_in, W_in,            // Dimensions passed to the kernel
        multiplier                   // Scalar multiplier
    );

    // Optional: Synchronize to catch potential errors from kernel launch (for debugging)
    // hipError_t err = hipGetLastError();
    // TORCH_CHECK(err == hipSuccess, "HIP error: %s", hipGetErrorString(err));

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_multiply_mean_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_multiply_mean_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a transposed convolution,
    then a fused element-wise multiplication by a scalar and global average pooling
    using a custom HIP kernel for improved performance on AMD GPUs.
    The second global average pooling in the original model is redundant
    when operating on 1x1 spatial dimensions and is implicitly handled by this fusion.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        self.multiplier = multiplier

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for scalar multiplication and global average pooling.
        # The original PyTorch code had two consecutive global average pooling operations:
        # x = x * self.multiplier
        # x = torch.mean(x, dim=[2, 3], keepdim=True)  # First global average pooling
        # x = torch.mean(x, dim=[2, 3], keepdim=True)  # Second global average pooling
        # The first mean reduces spatial dimensions to 1x1. The second mean on an
        # already 1x1 tensor is a no-op, returning the same values.
        # This fused kernel performs the multiplication and the first spatial mean,
        # effectively achieving the same result as the original sequence.
        return fused_ops.fused_multiply_mean_hip(x, self.multiplier)