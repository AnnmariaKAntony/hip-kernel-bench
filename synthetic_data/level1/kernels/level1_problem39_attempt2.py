import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

l2_norm_hip_cpp_source = """
#include <torch/extension.h> // Essential for PyTorch C++ API
#include <hip/hip_runtime.h>
#include <math.h> // For rsqrtf

// L2 normalization kernel: x / ||x||_2
// Each block processes one row (batch item) of the input tensor.
// Threads within a block cooperatively compute the sum of squares for their row
// using shared memory for reduction, then divide elements by the L2 norm.
__global__ void l2_norm_kernel(const float* x_ptr, float* out_ptr, int dim) {
    // blockIdx.x corresponds to the batch index (row index)
    int batch_idx = blockIdx.x;

    // Pointers to the start of the current row for input and output
    // Each row has 'dim' elements
    const float* row_in_ptr = x_ptr + batch_idx * dim;
    float* row_out_ptr = out_ptr + batch_idx * dim;

    // Dynamically allocated shared memory for sum of squares reduction
    // This memory is allocated per block and is visible to all threads in the block.
    extern __shared__ float s_sum_sq[];

    // Step 1: Compute partial sum of squares for elements assigned to this thread.
    // Each thread processes 'dim / blockDim.x' elements (approximately).
    float thread_sum_sq = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float val = row_in_ptr[j];
        thread_sum_sq += val * val;
    }

    // Store the thread's partial sum in shared memory.
    s_sum_sq[threadIdx.x] = thread_sum_sq;
    // Synchronize to ensure all threads have written their partial sums before reduction starts.
    __syncthreads();

    // Step 2: Perform reduction in shared memory to get the total sum of squares for the row.
    // This uses a parallel tree-reduction pattern.
    // For s = blockDim.x / 2, blockDim.x / 4, ..., 1
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        // Only the first 's' threads participate in this stage of reduction.
        if (threadIdx.x < s) {
            s_sum_sq[threadIdx.x] += s_sum_sq[threadIdx.x + s];
        }
        // Synchronize after each stage of reduction to ensure correct data propagation.
        __syncthreads();
    }

    // The total sum of squares for this row is now in s_sum_sq[0].
    // Only thread 0 in the block needs to read this value to calculate the norm.
    // Other threads will also read it, which is fine.
    float total_sum_sq_row = s_sum_sq[0];

    // Step 3: Calculate the inverse L2 norm (1 / sqrt(sum_sq)).
    // rsqrtf is the reciprocal square root function. It's often faster than sqrtf followed by division.
    // It also handles the case where total_sum_sq_row is 0.0f:
    // rsqrtf(0.0f) returns infinity, which when multiplied by 0.0f (if the input elements are 0),
    // results in NaN, matching PyTorch's behavior for L2 norm of a zero vector.
    float norm_inv = rsqrtf(total_sum_sq_row);

    // Step 4: Multiply each element of the row by the inverse norm.
    // Each thread again processes its assigned elements.
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        row_out_ptr[j] = row_in_ptr[j] * norm_inv;
    }
}

torch::Tensor l2_norm_hip(torch::Tensor x) {
    // Input tensor 'x' is expected to be of shape (batch_size, dim).
    TORCH_CHECK(x.dim() == 2, "Input tensor must be 2-dimensional (batch_size, dim)");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous");
    // On ROCm, PyTorch typically uses 'cuda' as the device type for HIP tensors.
    TORCH_CHECK(x.is_cuda(), "Input tensor must be a CUDA (HIP) tensor"); 
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");

    int batch_size = x.size(0);
    int dim = x.size(1);

    // Allocate the output tensor on the same device as the input.
    auto out = torch::empty_like(x);

    // Define kernel launch parameters.
    // Each thread block will process one row (batch item).
    const int num_blocks = batch_size;
    // A common block size; choose based on hardware and workload for optimal performance.
    // For efficient shared memory reduction, block_size should ideally be a power of 2.
    const int block_size = 256; 
    // Shared memory size required for the sum_sq reduction array.
    // It needs to hold 'block_size' float values.
    const int shared_mem_size = block_size * sizeof(float);

    // Launch the HIP kernel.
    l2_norm_kernel<<<num_blocks, block_size, shared_mem_size>>>(
        x.data_ptr<float>(), // Pointer to input data
        out.data_ptr<float>(), // Pointer to output data
        dim // Dimension of each row
    );

    // Check for any errors that occurred during kernel execution.
    // Using TORCH_CHECK for consistency with PyTorch error handling.
    hipError_t err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "HIP error: ", hipGetErrorString(err));

    return out;
}
"""

# Load the HIP kernel and its Python binding.
l2_norm_hip_extension = load_inline(
    name="l2_norm_hip_extension",
    cpp_sources=l2_norm_hip_cpp_source,
    functions=["l2_norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs L2 normalization using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Store the loaded HIP function as a member for easy access.
        self.l2_norm_hip_func = l2_norm_hip_extension.l2_norm_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies L2 normalization to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of shape (*, dim).

        Returns:
            torch.Tensor: Output tensor with L2 normalization applied, same shape as input.
        """
        return self.l2_norm_hip_func(x)

# The following functions are for testing and are not part of the required output.
def get_inputs():
    x = torch.rand(32768, 65535, device="cuda") # Use "cuda" for ROCm devices in PyTorch
    return [x]

def get_init_inputs():
    return []

if __name__ == '__main__':
    # Example usage and verification
    batch_size = 32768
    dim = 65535
    
    # Ensure a GPU is available
    if not torch.cuda.is_available():
        print("CUDA (HIP) device not available. Cannot run HIP kernel.")
    else:
        x_cpu = torch.rand(batch_size, dim, dtype=torch.float32)
        x_gpu = x_cpu.to("cuda")

        print(f"Input tensor shape: {x_gpu.shape}, device: {x_gpu.device}")

        # Instantiate the custom model
        model_new = ModelNew().eval()

        # Run the custom HIP kernel
        output_hip = model_new(x_gpu)
        print(f"Output from HIP kernel shape: {output_hip.shape}")

        # Compare with PyTorch's native implementation
        output_torch = x_gpu / torch.norm(x_gpu, p=2, dim=1, keepdim=True)
        print(f"Output from PyTorch native shape: {output_torch.shape}")

        # Check for numerical equivalence
        # L2 norm can have small numerical differences due to floating point arithmetic order
        is_close = torch.allclose(output_hip, output_torch, atol=1e-3, rtol=1e-3)
        print(f"Outputs are numerically close: {is_close}")

        if not is_close:
            # Print max absolute difference if not close
            max_abs_diff = torch.max(torch.abs(output_hip - output_torch))
            print(f"Max absolute difference: {max_abs_diff}")