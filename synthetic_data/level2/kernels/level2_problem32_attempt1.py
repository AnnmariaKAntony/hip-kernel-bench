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
#include <cmath>             // For fminf
#include <cfloat>            // For FLT_MAX

// Fused kernel for scalar multiplication and minimum reduction along the channel dimension.
// This kernel takes an input tensor of shape (N, C, H, W), multiplies each element
// by a scale_factor, and then finds the minimum value for each (N, H, W) spatial
// location across the C channels.
// The output tensor will have shape (N, 1, H, W).
__global__ void fused_scale_min_kernel(const float* input, float* output,
                                           int N, int C, int H, int W, float scale_factor) {
    // Each thread block is responsible for processing one (n, h, w) spatial location.
    // `spatial_idx` uniquely identifies this location across the entire batch.
    int spatial_idx = blockIdx.x;

    // Check if the current block index is within the bounds of valid spatial elements.
    if (spatial_idx >= (long long)N * H * W) {
        return;
    }

    // Decompose `spatial_idx` into (n, h, w) coordinates.
    // NCHW tensor format is assumed for input.
    long long hw_plane_size = (long long)H * W;
    int n = spatial_idx / hw_plane_size;
    int hw_idx = spatial_idx % hw_plane_size;
    int h = hw_idx / W;
    int w = hw_idx % W;

    // Shared memory for parallel reduction (minimum operation) within the block.
    // The size of this array (s_min_vals) is dynamically passed during kernel launch.
    extern __shared__ float s_min_vals[];

    // Each thread calculates a partial minimum over a subset of channels after scaling.
    // Initialize with the maximum possible float value to ensure any actual value is smaller.
    float thread_current_min = FLT_MAX; 
    
    // Calculate the base offset for the current (n, h, w) spatial slice in the input.
    // This points to input[n][0][h][w].
    long long input_base_offset = (long long)n * C * hw_plane_size + (long long)h * W + w;

    // `spatial_stride` is the offset to move from one channel to the next for the same (n, h, w).
    long long spatial_stride = hw_plane_size;

    // Loop through the channels, with each thread processing `blockDim.x` channels apart.
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        // Access input[n][c][h][w]
        float val = input[input_base_offset + (long long)c * spatial_stride];
        
        // Apply scalar multiplication
        val = val * scale_factor;

        thread_current_min = fminf(thread_current_min, val); // Update local minimum
    }

    // Store the thread's partial minimum in shared memory.
    s_min_vals[threadIdx.x] = thread_current_min;
    __syncthreads(); // Ensure all partial results are written to shared memory before reduction.

    // Perform parallel reduction (minimum) in shared memory.
    // This reduction pattern assumes `blockDim.x` is a power of 2 for efficiency.
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_min_vals[threadIdx.x] = fminf(s_min_vals[threadIdx.x], s_min_vals[threadIdx.x + s]);
        }
        __syncthreads(); // Synchronize after each step of reduction.
    }

    // The first thread (threadIdx.x == 0) holds the final minimum value for this (n, h, w) location.
    if (threadIdx.x == 0) {
        float final_min_val = s_min_vals[0];

        // Store the final result in the output tensor.
        // The output is (N, 1, H, W) and is flattened, so `spatial_idx` is its direct index.
        output[spatial_idx] = final_min_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_scale_min_hip(torch::Tensor input, float scale_factor) {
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

    // Create an empty output tensor on the GPU with the same data type as input.
    // The output shape is (N, 1, H, W) after the channel reduction.
    torch::Tensor output = torch::empty({N, 1, H, W}, input.options());

    // The total number of spatial elements (N * H * W) determines the number of blocks needed.
    // Each block processes one (n, h, w) spatial location independently.
    long long total_spatial_elements = (long long)N * H * W; 
    
    // Define the block size (number of threads per block).
    // A common and generally efficient block size, usually a power of 2.
    // For C=64, 256 is a good choice as it provides enough threads for reduction.
    const int block_size = 256; 

    // The number of blocks is equal to the total number of spatial elements.
    int num_blocks = total_spatial_elements;

    // Calculate the size of shared memory (in bytes) required per block.
    // This is `block_size` floats for the `s_min_vals` array.
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel.
    hipLaunchKernelGGL(fused_scale_min_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0, // 0 for default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       output.data_ptr<float>(),    // Pointer to output data
                       N, C, H, W,                  // Dimensions passed to the kernel
                       scale_factor                 // Scalar scaling factor
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_scale_min_ops = load_inline(
    name="fused_scale_min_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_scale_min_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused scalar multiplication
    and minimum reduction along the channel dimension using a custom HIP kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        self.scale_factor = scale_factor

        # Store a reference to the fused HIP operation
        self.fused_scale_min_op = fused_scale_min_ops.fused_scale_min_hip

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, height, width).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, height, width).
        """
        # Ensure the input tensor is on the GPU before processing.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for scalar multiplication and minimum reduction
        return self.fused_scale_min_op(x, self.scale_factor)