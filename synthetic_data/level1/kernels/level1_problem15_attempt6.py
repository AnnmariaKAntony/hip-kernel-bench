import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for lower triangular matrix multiplication
hip_kernel_source = """
#include <hip/hip_runtime.h>

// Kernel for matrix multiplication of two lower triangular matrices,
// ensuring the output is also lower triangular.
__global__ void lower_triangular_matmul_kernel(const float* A_ptr, const float* B_ptr, float* C_ptr, int N) {
    // Calculate global row and column index for the output matrix C
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Check bounds to ensure we are within the matrix dimensions
    if (row < N && col < N) {
        // If the current element is in the upper triangle (row < col),
        // it should be zero. We explicitly set it to zero and return,
        // avoiding unnecessary computation. This fuses the tril operation.
        if (row < col) {
            C_ptr[row * N + col] = 0.0f;
            return;
        }

        // Initialize sum for the dot product
        float sum = 0.0f;
        // Perform the dot product for C[row][col]
        // C[row][col] = sum_k (A[row][k] * B[k][col])
        // Since A is lower triangular, A[row][k] = 0 if k > row.
        // Since B is lower triangular, B[k][col] = 0 if k < col.
        // Therefore, the non-zero contributions for k are only when col <= k <= row.
        for (int k = col; k <= row; ++k) { // Optimized loop bounds leveraging lower triangular property
            sum += A_ptr[row * N + k] * B_ptr[k * N + col];
        }
        // Store the result in the output matrix C
        C_ptr[row * N + col] = sum;
    }
}

// Wrapper function to be called from PyTorch
torch::Tensor lower_triangular_matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are contiguous for optimal memory access in the kernel
    // and on the correct device (HIP device).
    A = A.contiguous().to(A.device());
    B = B.contiguous().to(B.device());

    // Get dimensions (assuming square matrices of size N x N)
    int N = A.size(0);

    // Create output tensor C, initialized to zeros, on the same device as A
    // Initializing to zeros is important because the kernel explicitly sets
    // upper triangle elements to 0, but this also covers any elements
    // that might not be processed if N is not a multiple of BLOCK_SIZE.
    auto C = torch::zeros_like(A);

    // Define block and grid dimensions for a 2D kernel launch
    const int BLOCK_SIZE_X = 32; // Threads per block in X dimension
    const int BLOCK_SIZE_Y = 32; // Threads per block in Y dimension

    dim3 block_dim(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 grid_dim(
        (N + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X, // Number of blocks in X
        (N + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y  // Number of blocks in Y
    );

    // Launch the HIP kernel
    hipLaunchKernelGGL(lower_triangular_matmul_kernel,
                       grid_dim,
                       block_dim,
                       0, // Amount of shared memory to allocate (0 for this kernel)
                       0, // Stream (0 for default stream)
                       A.data_ptr<float>(),
                       B.data_ptr<float>(),
                       C.data_ptr<float>(),
                       N);

    return C;
}
"""

# Load the HIP kernel
# FIX: 'extra_hip_cflags' is not a valid argument for load_inline.
# Use 'extra_cflags' for compiler flags, which will be passed to hipcc when CXX is set to hipcc.
lower_triangular_matmul_module = load_inline(
    name="lower_triangular_matmul_module",
    cpp_sources=hip_kernel_source,
    functions=["lower_triangular_matmul_hip"],
    verbose=True,
    extra_cflags=["-O3"], # Corrected from extra_hip_cflags to extra_cflags
)


class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (C = A * B) where A and B are lower triangular matrices.
    Uses a custom HIP kernel for performance, fusing matmul and tril operations.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Store the loaded HIP function as a member of the module
        self.lower_triangular_matmul_hip = lower_triangular_matmul_module.lower_triangular_matmul_hip

    def forward(self, A, B):
        """
        Performs matrix multiplication of lower triangular matrices A and B using a custom HIP kernel.

        Args:
            A (torch.Tensor): Lower triangular matrix of shape (N, N).
            B (torch.Tensor): Lower triangular matrix of shape (N, N).

        Returns:
            torch.Tensor: The result of matrix multiplication C of shape (N, N), which is also lower triangular.
        """
        # Ensure inputs are on the GPU (HIP device)
        if not A.is_cuda:
            A = A.cuda()
        if not B.is_cuda:
            B = B.cuda()

        # Call the custom HIP kernel
        return self.lower_triangular_matmul_hip(A, B)

# M = 4096 (This is part of the input generation, not the model itself)
def get_inputs():
    M = 4096
    A = torch.rand(M, M)
    B = torch.rand(M, M)
    A = torch.tril(A)
    B = torch.tril(B)
    return [A, B]

def get_init_inputs():
    return []