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
#include <cmath>             // For sqrtf

// Fused kernel for Group Normalization, LeakyReLU activation, and element-wise sum (x + x).
// Input: (N, C) tensor. Output: (N, C) tensor.
// Each block processes one group for one batch item.
// It calculates mean and variance for that group, normalizes, applies affine parameters,
// then applies LeakyReLU, and finally multiplies by 2 (x + x).
__global__ void fused_group_norm_leaky_relu_sum_kernel(
    const float* input,
    const float* gamma, // learnable weight of GroupNorm
    const float* beta,  // learnable bias of GroupNorm
    float* output,
    float eps,
    float negative_slope,
    int N, // batch_size
    int C, // hidden_size (num_channels)
    int G  // num_groups
) {
    // Each block is responsible for one group within one batch item.
    // gridDim.x = N, gridDim.y = G
    int n_idx = blockIdx.x; // Batch index
    int g_idx = blockIdx.y; // Group index

    if (n_idx >= N || g_idx >= G) {
        return; // Guard against out-of-bounds block indices
    }

    int CpG = C / G; // Channels per group

    // Calculate the starting channel index for this group within the full channel dimension
    int group_start_channel_global_idx = g_idx * CpG;
    // Offset for the current batch item's data in the global input/output tensor
    long long batch_offset = (long long)n_idx * C;

    // Use shared memory for reduction (mean and variance).
    // The size of this shared memory array is passed via the kernel launch configuration.
    extern __shared__ float s_data[]; 
    // s_data will store partial sums/sum_sq_diffs for the current group.

    // --- Pass 1: Calculate sum for mean within this group ---
    float thread_partial_sum = 0.0f;
    for (int c_offset = threadIdx.x; c_offset < CpG; c_offset += blockDim.x) {
        thread_partial_sum += input[batch_offset + group_start_channel_global_idx + c_offset];
    }

    s_data[threadIdx.x] = thread_partial_sum;
    __syncthreads(); // Ensure all partial sums are written to shared memory

    // Perform parallel reduction in shared memory to get total sum for the group.
    // This reduction loop assumes blockDim.x is a power of 2 for optimal performance.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    float mean_val;
    // Only the first thread in the block calculates the final mean and stores it in shared memory.
    if (threadIdx.x == 0) {
        mean_val = s_data[0] / CpG;
        s_data[0] = mean_val; // Store the computed mean for all threads to access
    }
    __syncthreads(); // Ensure the mean_val is available to all threads in the block
    mean_val = s_data[0]; // All threads read the mean from shared memory


    // --- Pass 2: Calculate sum of squared differences for variance within this group ---
    float thread_partial_sum_sq_diff = 0.0f;
    for (int c_offset = threadIdx.x; c_offset < CpG; c_offset += blockDim.x) {
        float val = input[batch_offset + group_start_channel_global_idx + c_offset];
        thread_partial_sum_sq_diff += (val - mean_val) * (val - mean_val);
    }

    s_data[threadIdx.x] = thread_partial_sum_sq_diff; // Overwrite previous sum with sum_sq_diff
    __syncthreads(); // Ensure all partial sum_sq_diffs are written to shared memory

    // Perform parallel reduction in shared memory to get total sum of squared differences.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    float std_dev_val;
    // Only the first thread in the block calculates the final std_dev and stores it in shared memory.
    if (threadIdx.x == 0) {
        float variance_val = s_data[0] / CpG;
        std_dev_val = sqrtf(variance_val + eps);
        s_data[0] = std_dev_val; // Store the computed std_dev for all threads to access
    }
    __syncthreads(); // Ensure the std_dev_val is available to all threads in the block
    std_dev_val = s_data[0]; // All threads read the std_dev from shared memory

    // --- Pass 3: Normalize, apply affine, LeakyReLU, and (x + x) ---
    for (int c_offset = threadIdx.x; c_offset < CpG; c_offset += blockDim.x) {
        int current_global_channel_idx = group_start_channel_global_idx + c_offset;
        long long current_global_idx = batch_offset + current_global_channel_idx;

        float x_val = input[current_global_idx];
        
        // 1. Group Normalization: (x - mean) / sqrt(variance + eps)
        float normalized_val = (x_val - mean_val) / std_dev_val;
        // Apply affine transformation (gamma and beta are per-channel)
        normalized_val = normalized_val * gamma[current_global_channel_idx] + beta[current_global_channel_idx];

        // 2. LeakyReLU activation
        float leaky_relu_val = (normalized_val > 0) ? normalized_val : normalized_val * negative_slope;

        // 3. Element-wise sum (x + x), which is equivalent to 2 * x
        output[current_global_idx] = leaky_relu_val * 2.0f;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_group_norm_leaky_relu_sum_hip(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    float negative_slope,
    int num_groups
) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(gamma.is_cuda(), "Gamma tensor (GroupNorm weight) must be on GPU");
    TORCH_CHECK(beta.is_cuda(), "Beta tensor (GroupNorm bias) must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(gamma.is_floating_point(), "Gamma tensor must be a floating-point type");
    TORCH_CHECK(beta.is_floating_point(), "Beta tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(gamma.dtype() == torch::kFloat32, "Gamma tensor must be float32");
    TORCH_CHECK(beta.dtype() == torch::kFloat32, "Beta tensor must be float32");
    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2-dimensional (N, C)");
    TORCH_CHECK(gamma.dim() == 1, "Gamma tensor must be 1-dimensional (C)");
    TORCH_CHECK(beta.dim() == 1, "Beta tensor must be 1-dimensional (C)");
    TORCH_CHECK(input.size(1) == gamma.size(0), "Input channels must match gamma size");
    TORCH_CHECK(input.size(1) == beta.size(0), "Input channels must match beta size");
    TORCH_CHECK(input.size(1) % num_groups == 0, "Number of channels (hidden_size) must be divisible by num_groups");

    // Get dimensions
    int N = input.size(0); // batch_size
    int C = input.size(1); // hidden_size (num_channels)
    int G = num_groups;    // num_groups

    // Create an empty output tensor on the GPU with the same shape as input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters.
    // Each block processes one group for one batch item.
    // So, the grid dimensions will be (N, G).
    dim3 blocks(N, G);
    
    // A common and generally efficient block size (power of 2 for reduction)
    const int block_size = 256; 

    // Dynamically allocated shared memory size per block for the reduction array.
    // It needs to be block_size * sizeof(float) to store partial sums.
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // CRITICAL RULE 3: <<<blocks, threads, shared_mem_size>>> launch syntax
    hipLaunchKernelGGL(fused_group_norm_leaky_relu_sum_kernel,
                       blocks, dim3(block_size), shared_mem_bytes, 0, // 0 for default stream
                       input.data_ptr<float>(),     // Pointer to input data (N, C)
                       gamma.data_ptr<float>(),     // Pointer to GroupNorm weight (C)
                       beta.data_ptr<float>(),      // Pointer to GroupNorm bias (C)
                       output.data_ptr<float>(),    // Pointer to output data (N, C)
                       eps,                         // Epsilon for GroupNorm
                       negative_slope,              // Negative slope for LeakyReLU
                       N, C, G                      // Dimensions passed to the kernel
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_group_norm_leaky_relu_sum_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_group_norm_leaky_relu_sum_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (nn.Linear)
    followed by a fused Group Normalization, LeakyReLU, and element-wise sum (x + x)
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.fc = nn.Linear(input_size, hidden_size).cuda()
        
        # Instantiate nn.GroupNorm temporarily to get its learnable parameters (weight and bias).
        # We will not use its forward method; its logic is fused into our custom kernel.
        gn_layer_for_params = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps).cuda()
        self.gn_weight = gn_layer_for_params.weight # This is gamma in the kernel
        self.gn_bias = gn_layer_for_params.bias     # This is beta in the kernel
        self.gn_eps = eps
        
        self.negative_slope = negative_slope
        self.num_groups = num_groups # Store num_groups to pass to the kernel

        # Store a reference to the fused HIP kernel function
        self.fused_op = fused_ops.fused_group_norm_leaky_relu_sum_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing by nn.Linear
        if not x.is_cuda:
            x = x.cuda()

        # 1. Matrix multiplication (nn.Linear)
        # Output shape: (batch_size, hidden_size)
        x = self.fc(x)

        # 2. Fused Group Normalization, LeakyReLU, and element-wise sum (x + x)
        # The custom HIP kernel replaces self.gn(x), self.leaky_relu(x), and x + x.
        x = self.fused_op(
            x,
            self.gn_weight,
            self.gn_bias,
            self.gn_eps,
            self.negative_slope,
            self.num_groups
        )
        
        return x