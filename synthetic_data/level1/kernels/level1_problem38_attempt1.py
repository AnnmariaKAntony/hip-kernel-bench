import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

l1_normalize_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fabsf

// Define block size for the kernel. A common good size for many AMD GPUs.
#define L1_NORM_BLOCK_SIZE 256

__global__ void l1_normalize_kernel(const float* x_in, float* x_out, int batch_size, int dim) {
    int batch_idx = blockIdx.x; // Each block handles one batch item (row)

    if (batch_idx >= batch_size) {
        return; // Guard against excess blocks
    }

    // Shared memory for reduction within the block.
    // Declared as extern __shared__ and allocated dynamically at kernel launch.
    extern __shared__ float s_abs_sum_partial[];

    float thread_abs_sum = 0.0f;
    const int row_start_idx = batch_idx * dim;

    // Phase 1: Each thread computes a partial sum of absolute values for its assigned elements.
    // This loop handles cases where 'dim' is larger than 'blockDim.x'.
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        thread_abs_sum += fabsf(x_in[row_start_idx + j]);
    }

    s_abs_sum_partial[threadIdx.x] = thread_abs_sum;
    __syncthreads(); // Synchronize to ensure all partial sums are written to shared memory.

    // Phase 2: Parallel reduction in shared memory to get the total sum for the row.
    // This uses a standard parallel reduction pattern.
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_abs_sum_partial[threadIdx.x] += s_abs_sum_partial[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each reduction step.
    }

    // Phase 3: The master thread (threadIdx.x == 0) now has the total sum in s_abs_sum_partial[0].
    // All threads can access this value after the final __syncthreads().
    float final_mean_abs = s_abs_sum_partial[0] / dim;

    // PyTorch's `x / torch.mean(torch.abs(x), ...)` behavior for a mean of 0.0
    // (e.g., all elements in a row are 0) results in +/- infinity or NaN.
    // The standard floating-point division behavior handles this correctly.
    // No explicit check for division by zero is added to match PyTorch's default behavior.

    // Phase 4: Each thread divides its assigned elements by the computed mean.
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        x_out[row_start_idx + j] = x_in[row_start_idx + j] / final_mean_abs;
    }
}

torch::Tensor l1_normalize_hip(torch::Tensor x) {
    // Input validation
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on a HIP (CUDA) device.");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous.");
    TORCH_CHECK(x.scalar_type() == torch::kFloat, "Input tensor must be of float type.");
    TORCH_CHECK(x.dim() == 2, "Input tensor must be 2D (batch_size, dim) for this kernel.");

    int batch_size = x.size(0);
    int dim = x.size(1);

    auto output = torch::empty_like(x); // Create an output tensor of the same shape and type

    // Kernel launch parameters
    const int block_size = L1_NORM_BLOCK_SIZE; // Threads per block
    const int num_blocks = batch_size;         // One block per row

    // Calculate dynamic shared memory size required for the reduction array.
    // This is `block_size * sizeof(float)` because `s_abs_sum_partial` needs to hold
    // one float for each thread in the block during the reduction.
    size_t shared_mem_size = block_size * sizeof(float);

    // Launch the HIP kernel
    hipLaunchKernelGGL(l1_normalize_kernel,
                       dim3(num_blocks),    // Grid dimensions (number of blocks)
                       dim3(block_size),    // Block dimensions (threads per block)
                       shared_mem_size,     // Dynamic shared memory size in bytes
                       0,                   // Stream (0 for default stream)
                       x.data_ptr<float>(), // Pointer to input data
                       output.data_ptr<float>(), // Pointer to output data
                       batch_size,
                       dim);

    // PyTorch's C++ extension usually handles `hipGetLastError()` checks internally
    // after a kernel launch wrapped by AT_HIP_CHECK, so an explicit check here is
    // often not strictly necessary but can be added for explicit debugging.
    // HIP_CHECK(hipGetLastError());

    return output;
}
"""

# Load the HIP kernel inline using torch.utils.cpp_extension
l1_normalize_module = load_inline(
    name="l1_normalize_module",
    cpp_sources=l1_normalize_cpp_source,
    functions=["l1_normalize_hip"],
    verbose=False, # Set to True for verbose compilation output
)

class ModelNew(nn.Module):
    """
    Optimized model that performs L1 normalization using a custom HIP kernel.
    """
    def __init__(self):
        """
        Initializes the L1 normalization layer with the custom HIP kernel.
        """
        super(ModelNew, self).__init__()
        # Store the loaded HIP function as a member of the module
        self.l1_normalize_op = l1_normalize_module.l1_normalize_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies L1 normalization to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, dim).

        Returns:
            torch.Tensor: Output tensor with L1 normalization applied, same shape as input.
        """
        # Ensure the input tensor is on the CUDA (HIP) device before calling the kernel
        if not x.is_cuda:
            x = x.to('cuda')
        return self.l1_normalize_op(x)