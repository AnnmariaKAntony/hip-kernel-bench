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
#include <cmath>             // For basic math functions, though not strictly needed for this kernel

// Fused kernel for calculating the mean over spatial dimensions (D, H, W)
// for each (N, C) slice, and then subtracting this mean from the original slice.
// Input tensor is NCDHW.
__global__ void fused_mean_subtract_kernel(const float* input, float* output,
                                           int N, int C, int D, int H, int W) {
    // Each block processes one (N, C) slice
    int nc_idx = blockIdx.x;

    // Calculate N and C indices for the current slice
    int n = nc_idx / C;
    int c = nc_idx % C;

    // Calculate the total number of spatial elements in one (D, H, W) slice
    long long spatial_elements_per_slice = (long long)D * H * W;

    // Calculate the starting index for the current (N, C) slice in the input tensor (NCDHW format)
    long long input_slice_offset = (long long)n * C * spatial_elements_per_slice + (long long)c * spatial_elements_per_slice;

    // Dynamically allocated shared memory for reduction.
    // s_sum[0] will eventually store the total sum, then the mean for the block.
    extern __shared__ float s_sum[]; 

    float thread_partial_sum = 0.0f;
    // Each thread processes multiple elements from the current (N, C) slice for summation
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        thread_partial_sum += input[input_slice_offset + i];
    }

    // Store thread's partial sum in shared memory
    s_sum[threadIdx.x] = thread_partial_sum;
    __syncthreads(); // Synchronize to ensure all partial sums are written to shared memory

    // Perform parallel reduction in shared memory
    // This loop assumes blockDim.x is a power of 2 for optimal performance
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    float mean_val;
    // Only the first thread (threadIdx.x == 0) calculates the final mean and stores it
    if (threadIdx.x == 0) {
        float total_sum_for_slice = s_sum[0];
        mean_val = total_sum_for_slice / spatial_elements_per_slice;
        // Store the computed mean in shared memory, e.g., at s_sum[0], for all threads to access
        s_sum[0] = mean_val;
    }
    __syncthreads(); // Ensure the mean_val is available to all threads in the block

    // All threads read the mean and perform subtraction
    mean_val = s_sum[0]; // Read the mean from shared memory

    // Each thread processes multiple elements from the current (N, C) slice for subtraction
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        output[input_slice_offset + i] = input[input_slice_offset + i] - mean_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_mean_subtract_hip(torch::Tensor input) {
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

    // Output tensor will have the same shape as input
    torch::Tensor output = torch::empty_like(input);

    // Each block processes one (N, C) pair. So, num_blocks = N * C.
    int num_nc_pairs = N * C; 
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    int num_blocks = num_nc_pairs; 

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // CRITICAL RULE 3: <<<blocks, threads, shared_mem_size>>> launch syntax
    fused_mean_subtract_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        N, C, D, H, W                // Dimensions passed to the kernel
    );

    // Optional: Synchronize to catch potential errors from kernel launch (for debugging)
    // hipError_t err = hipGetLastError();
    // TORCH_CHECK(err == hipSuccess, "HIP error: %s", hipGetErrorString(err));

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_mean_subtract_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_mean_subtract_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution,
    Batch Normalization, then a fused mean calculation and subtraction
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias).cuda()
        # Initialize the batch normalization layer and move it to the GPU
        self.batch_norm = nn.BatchNorm3d(out_channels).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_mean_subtract_op = fused_ops.fused_mean_subtract_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        # Perform batch normalization
        x = self.batch_norm(x)

        # Call the fused HIP kernel for mean calculation and subtraction
        # This replaces: x = x - torch.mean(x, dim=(2, 3, 4), keepdim=True)
        return self.fused_mean_subtract_op(x)