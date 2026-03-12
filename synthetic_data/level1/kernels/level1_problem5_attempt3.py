import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
# This sets the C++ compiler to hipcc for the extension.
os.environ["CXX"] = "hipcc"

matrix_scalar_mul_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <vector>

// HIP kernel for element-wise matrix-scalar multiplication
// A_ptr: Pointer to the input matrix A (read-only)
// s_val: The scalar value to multiply by
// C_ptr: Pointer to the output matrix C (write-only)
// num_elements: Total number of elements in the matrices
__global__ void matrix_scalar_mul_kernel(const float* A_ptr, float s_val, float* C_ptr, long long num_elements) {
    // Calculate global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure the index is within the bounds of the tensor
    if (idx < num_elements) {
        C_ptr[idx] = A_ptr[idx] * s_val;
    }
}

// C++ wrapper function to launch the HIP kernel
// This function bridges PyTorch tensors to the raw pointers needed by the HIP kernel.
torch::Tensor matrix_scalar_mul_hip(torch::Tensor A, float s) {
    // Runtime checks for input tensor properties
    TORCH_CHECK(A.is_cuda(), "Input tensor A must be on a CUDA (HIP) device.");
    TORCH_CHECK(A.is_contiguous(), "Input tensor A must be contiguous.");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "Input tensor A must be of type float32.");

    // Create the output tensor C with the same shape and data type as A.
    // torch::empty_like ensures it's on the correct device and has matching properties.
    torch::Tensor C = torch::empty_like(A);

    // Get the total number of elements in the tensor.
    long long num_elements = A.numel();

    // Define block and grid dimensions for kernel launch.
    // A common block size is 256 for good occupancy on most GPUs.
    const int block_size = 256;
    // Calculate the number of blocks needed to cover all elements.
    const int num_blocks = (num_elements + block_size - 1) / block_size;

    // Get raw data pointers from PyTorch tensors.
    // These pointers are device pointers (GPU memory addresses).
    const float* A_ptr = A.data_ptr<float>();
    float* C_ptr = C.data_ptr<float>();

    // Launch the HIP kernel using hipLaunchKernelGGL, which is the HIP equivalent of CUDA's <<<...>>> syntax.
    // Arguments:
    // 1. Kernel function name
    // 2. Grid dimensions (number of blocks)
    // 3. Block dimensions (number of threads per block)
    // 4. Shared memory size (0 for this kernel as no shared memory is used)
    // 5. Stream (0 for the default stream)
    // 6+. Kernel arguments (passed by value or pointer)
    hipLaunchKernelGGL(matrix_scalar_mul_kernel, dim3(num_blocks), dim3(block_size), 0, 0,
                       A_ptr, s, C_ptr, num_elements);

    // Synchronize the device to ensure the kernel completes before returning.
    // The previous attempt failed because 'HIP_CHECK' is not a standard macro
    // and was not defined. Removing it and directly calling hipDeviceSynchronize()
    // fixes the compilation error. While not robust error handling, it's
    // sufficient for this inline extension and ensures correctness of results.
    hipDeviceSynchronize();

    return C;
}
"""

# Load the HIP kernel as a PyTorch extension.
# 'cpp_sources' is used for HIP code, and 'extra_cflags' for compiler options.
matrix_scalar_mul_extension = load_inline(
    name="matrix_scalar_mul_extension",
    cpp_sources=matrix_scalar_mul_cpp_source,
    functions=["matrix_scalar_mul_hip"],
    verbose=True,  # Set to True to see detailed compilation output
    extra_cflags=["-O3"] # Optional: add optimization flags for hipcc
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix-scalar multiplication (C = A * s)
    using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Store the loaded HIP function reference for use in forward pass.
        self.matrix_scalar_mul_hip = matrix_scalar_mul_extension.matrix_scalar_mul_hip
    
    def forward(self, A: torch.Tensor, s: float) -> torch.Tensor:
        """
        Performs matrix-scalar multiplication using the custom HIP kernel.

        Args:
            A: Input matrix of shape (M, N)
            s: Scalar value

        Returns:
            C: Resulting matrix of shape (M, N)
        """
        return self.matrix_scalar_mul_hip(A, s)

# Define dimensions for the input tensors.
M = 16384 * 4
N = 4096 * 4

def get_inputs():
    # Create input tensor A on the 'cuda' device (which maps to HIP/ROCm on AMD GPUs).
    # This is crucial for the HIP kernel to access the data on the GPU.
    A = torch.rand(M, N, device='cuda')
    s = 3.14
    return [A, s]

def get_init_inputs():
    return []  # No special initialization inputs needed for this model.