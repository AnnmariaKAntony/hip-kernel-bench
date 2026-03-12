import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP C++ source code for Instance Normalization
instance_norm_hip_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf, rsqrtf

// Kernel to compute mean and variance for each (N, C) slice
// Each block processes one (N, C) slice.
// Uses dynamic shared memory for reduction.
__global__ void instance_norm_mean_var_kernel(
    const float* x_ptr,
    float* mean_out_ptr,
    float* var_out_ptr,
    int N, int C, int H, int W) {

    // Each block is responsible for one (N, C) slice
    int nc_idx = blockIdx.x; // Corresponds to n * C + c

    // Offset to the start of the current (n, c) slice in global memory
    // x_ptr points to the beginning of the (N, C, H, W) tensor
    const float* current_slice_base_ptr = x_ptr + (long long)nc_idx * H * W;

    // Dynamically allocated shared memory for sum and sum_sq reduction
    // size = 2 * blockDim.x * sizeof(float)
    extern __shared__ float s_data[];
    float* s_sum = s_data;
    float* s_sum_sq = s_data + blockDim.x;

    float thread_local_sum = 0.0f;
    float thread_local_sum_sq = 0.0f;

    // Each thread processes multiple elements in its assigned (N, C) slice
    int total_hw = H * W;
    for (int idx = threadIdx.x; idx < total_hw; idx += blockDim.x) {
        float val = current_slice_base_ptr[idx];
        thread_local_sum += val;
        thread_local_sum_sq += val * val;
    }

    // Store thread-local sums into shared memory
    s_sum[threadIdx.x] = thread_local_sum;
    s_sum_sq[threadIdx.x] = thread_local_sum_sq;
    __syncthreads();

    // Perform parallel reduction within the block using shared memory
    // Assumes blockDim.x is a power of 2 for efficient reduction
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_sum_sq[threadIdx.x] += s_sum_sq[threadIdx.x + s];
        }
        __syncthreads();
    }

    // The first thread in the block writes the final mean and variance
    if (threadIdx.x == 0) {
        float mean = s_sum[0] / total_hw;
        float var = s_sum_sq[0] / total_hw - mean * mean;

        // Ensure non-negative variance (numerical stability)
        if (var < 0.0f) var = 0.0f;

        mean_out_ptr[nc_idx] = mean;
        var_out_ptr[nc_idx] = var;
    }
}

// Kernel to apply normalization using pre-computed mean and variance
// Each thread processes one output element.
__global__ void instance_norm_normalize_kernel(
    const float* x_ptr,
    const float* mean_in_ptr,
    const float* var_in_ptr,
    float* out_ptr,
    int N, int C, int H, int W,
    float epsilon) {

    long long total_elements = (long long)N * C * H * W;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements) {
        // Calculate the (n, c) index corresponding to the current element
        // idx = n * C * H * W + c * H * W + h * W + w
        // nc_idx = n * C + c
        int nc_idx = idx / (H * W);

        float current_mean = mean_in_ptr[nc_idx];
        float current_var = var_in_ptr[nc_idx];

        // Calculate inverse standard deviation
        // Using rsqrtf for potential performance gain over 1.0f / sqrtf
        float inv_std = rsqrtf(current_var + epsilon);

        out_ptr[idx] = (x_ptr[idx] - current_mean) * inv_std;
    }
}

// Python binding function for PyTorch
torch::Tensor instance_norm_hip(torch::Tensor x, float epsilon) {
    // Basic checks for input tensor
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat, "Input tensor must be float");
    TORCH_CHECK(x.dim() == 4, "Input tensor must be 4D (N, C, H, W)");

    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    // Allocate output tensor on the GPU
    auto out = torch::empty_like(x);

    // Allocate temporary tensors for mean and variance
    // These will have shape (N, C)
    auto mean_out = torch::empty({N, C}, x.options());
    auto var_out = torch::empty({N, C}, x.options());

    // --- Launch Kernel 1: Compute Mean and Variance ---
    int num_nc_slices = N * C;
    int block_size_mean_var = 256; // A common block size for reductions
    // Each block handles one (N, C) slice
    int grid_size_mean_var = num_nc_slices;

    // Calculate dynamic shared memory size required for mean_var kernel
    // 2 * block_size_mean_var floats (one for sum, one for sum_sq)
    size_t shared_mem_size_mean_var = 2 * block_size_mean_var * sizeof(float);

    hipLaunchKernelGGL(instance_norm_mean_var_kernel,
                       dim3(grid_size_mean_var),
                       dim3(block_size_mean_var),
                       shared_mem_size_mean_var, // Dynamic shared memory size
                       0, // Stream 0 (default stream)
                       x.data_ptr<float>(),
                       mean_out.data_ptr<float>(),
                       var_out.data_ptr<float>(),
                       N, C, H, W);

    // --- Launch Kernel 2: Apply Normalization ---
    long long total_elements = (long long)N * C * H * W;
    int block_size_normalize = 256; // Common block size for element-wise operations
    // Calculate grid size to cover all elements
    int grid_size_normalize = (total_elements + block_size_normalize - 1) / block_size_normalize;

    hipLaunchKernelGGL(instance_norm_normalize_kernel,
                       dim3(grid_size_normalize),
                       dim3(block_size_normalize),
                       0, // No dynamic shared memory needed for this kernel
                       0, // Stream 0 (default stream)
                       x.data_ptr<float>(),
                       mean_out.data_ptr<float>(),
                       var_out.data_ptr<float>(),
                       out.data_ptr<float>(),
                       N, C, H, W,
                       epsilon);

    return out;
}
"""

# Load the HIP kernel as a PyTorch C++ extension
instance_norm_module = load_inline(
    name="instance_norm_hip_module",
    cpp_sources=instance_norm_hip_cpp_source,
    functions=["instance_norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs Instance Normalization using a custom HIP kernel.
    """
    def __init__(self, num_features: int):
        """
        Initializes the ModelNew with the InstanceNorm parameters.

        Args:
            num_features (int): Number of features in the input tensor.
                                This argument is kept for compatibility with the original
                                Model's signature, but the kernel infers C from input shape.
        """
        super(ModelNew, self).__init__()
        # Default epsilon for nn.InstanceNorm2d is 1e-05
        self.epsilon = 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor: # FIX: Changed `torch::Tensor` to `torch.Tensor`
        """
        Applies Instance Normalization to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features, height, width).

        Returns:
            torch.Tensor: Output tensor with Instance Normalization applied, same shape as input.
        """
        # Ensure input is on the correct device
        if not x.is_cuda:
            x = x.cuda()
        # Call the custom HIP kernel function
        return instance_norm_module.instance_norm_hip(x, self.epsilon)

# Example usage and testing (optional, but good for verification)
if __name__ == '__main__':
    batch_size = 112
    features = 64
    dim1 = 512
    dim2 = 512

    # Original PyTorch model
    model_ref = nn.InstanceNorm2d(num_features=features).cuda()
    model_custom = ModelNew(num_features=features).cuda()

    x_cpu = torch.rand(batch_size, features, dim1, dim2, dtype=torch.float32)
    x_gpu = x_cpu.cuda()

    # Test custom kernel
    output_custom = model_custom(x_gpu)

    # Test reference PyTorch
    output_ref = model_ref(x_gpu)

    # Compare results
    # InstanceNorm2d has learnable parameters by default (affine=True),
    # but we are only replicating the core normalization logic here.
    # To make a fair comparison with nn.InstanceNorm2d,
    # we should set affine=False in nn.InstanceNorm2d.
    # Let's create a reference model without affine parameters for a direct comparison
    # of just mean/variance normalization.
    model_ref_no_affine = nn.InstanceNorm2d(num_features=features, affine=False).cuda()
    output_ref_no_affine = model_ref_no_affine(x_gpu)


    # Check if the outputs are close
    tolerance = 1e-3 # InstanceNorm can have slight numerical differences
    if torch.allclose(output_custom, output_ref_no_affine, atol=tolerance, rtol=tolerance):
        print("Outputs match between custom kernel and nn.InstanceNorm2d(affine=False)!")
    else:
        print("Outputs DO NOT match!")
        diff = torch.abs(output_custom - output_ref_no_affine)
        print(f"Max absolute difference: {diff.max().item()}")
        print(f"Mean absolute difference: {diff.mean().item()}")

    print(f"Custom kernel output shape: {output_custom.shape}")
    print(f"Reference output shape: {output_ref_no_affine.shape}")

    # Verify that the custom kernel uses the GPU
    print(f"Custom kernel output device: {output_custom.device}")