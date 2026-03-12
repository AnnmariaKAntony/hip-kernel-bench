import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_cpp_source = """
// CRITICAL RULE 2: Use #include <hip/hip_runtime.h>
#include <hip/hip_runtime.h>
#include <torch/extension.h>
// Removed <vector>, <cstdio>, <cstdlib> as they are not strictly needed
// or are replaced by TORCH_CHECK for error handling in the C++ wrapper.

// Define tile dimensions for shared memory optimization
// TILE_DIM = 32 is a common choice, making a block of 32x32 = 1024 threads.
// This allows each thread block to compute a 32x32 tile of the output matrix.
#define TILE_DIM 32

__global__ void matmul_kernel(const float* A, const float* B, float* C, int N) {
    // Shared memory for tiles of A and B.
    // Each thread block loads a TILE_DIM x TILE_DIM portion of A and B into shared memory.
    // This reduces global memory access and exploits data locality.
    __shared__ float As[TILE_DIM][TILE_DIM];
    __shared__ float Bs[TILE_DIM][TILE_DIM];

    // Calculate the global row and column indices for the C matrix element
    // that this thread is responsible for computing.
    int C_row_global = blockIdx.y * TILE_DIM + threadIdx.y;
    int C_col_global = blockIdx.x * TILE_DIM + threadIdx.x;

    // Accumulator for the C[C_row_global][C_col_global] element.
    float C_value = 0;

    // Iterate over the K dimension (inner product dimension) of the matrix multiplication.
    // Each iteration processes a TILE_DIM-sized "slice" of the K dimension.
    for (int k_idx = 0; k_idx < N; k_idx += TILE_DIM) {
        // Load a tile of matrix A into shared memory (As).
        // Each thread loads one element from global memory A into shared memory As.
        // A[C_row_global][k_idx + threadIdx.x] is loaded into As[threadIdx.y][threadIdx.x].
        // The index `k_idx + threadIdx.x` corresponds to the column in A.
        // Bounds check for A: ensure C_row_global and (k_idx + threadIdx.x) are within N.
        if (C_row_global < N && (k_idx + threadIdx.x) < N) {
            As[threadIdx.y][threadIdx.x] = A[C_row_global * N + (k_idx + threadIdx.x)];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f; // Pad with zeros if out of bounds
        }

        // Load a tile of matrix B into shared memory (Bs).
        // Each thread loads one element from global memory B into shared memory Bs.
        // B[k_idx + threadIdx.y][C_col_global] is loaded into Bs[threadIdx.y][threadIdx.x].
        // The index `k_idx + threadIdx.y` corresponds to the row in B.
        // Bounds check for B: ensure (k_idx + threadIdx.y) and C_col_global are within N.
        if ((k_idx + threadIdx.y) < N && C_col_global < N) {
            Bs[threadIdx.y][threadIdx.x] = B[(k_idx + threadIdx.y) * N + C_col_global];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f; // Pad with zeros if out of bounds
        }

        // Synchronize all threads in the block.
        // This ensures that all elements of As and Bs tiles are loaded into shared memory
        // before any thread starts using them for computation.
        __syncthreads();

        // Perform the dot product for the current tile.
        // C_value += As[threadIdx.y][i] * Bs[i][threadIdx.x]
        // This computes a partial sum for C[C_row_global][C_col_global] using the loaded tiles.
        for (int i = 0; i < TILE_DIM; ++i) {
            C_value += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }

        // Synchronize all threads in the block again.
        // This ensures all threads have finished their computation on the current shared data
        // before the next iteration loads new data into shared memory.
        __syncthreads();
    }

    // Write the final accumulated result to global memory, if within matrix bounds.
    if (C_row_global < N && C_col_global < N) {
        C[C_row_global * N + C_col_global] = C_value;
    }
}

// C++ wrapper function to expose the HIP kernel to PyTorch.
torch::Tensor symmetric_matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Input validation checks
    // FIX: Changed A.is_hip() to A.is_cuda() and B.is_hip() to B.is_cuda().
    // PyTorch on ROCm typically reports GPU tensors as 'cuda' devices, not 'hip'.
    TORCH_CHECK(A.is_cuda(), "Input tensor A must be a CUDA tensor (on AMD GPU via ROCm)");
    TORCH_CHECK(B.is_cuda(), "Input tensor B must be a CUDA tensor (on AMD GPU via ROCm)");
    TORCH_CHECK(A.scalar_type() == torch::kFloat, "Input tensor A must be of float32 type");
    TORCH_CHECK(B.scalar_type() == torch::kFloat, "Input tensor B must be of float32 type");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "Inputs must be 2D matrices");
    TORCH_CHECK(A.size(0) == A.size(1) && B.size(0) == B.size(1), "Inputs must be square matrices");
    TORCH_CHECK(A.size(0) == B.size(0), "Matrices A and B must have the same dimension N");

    int N = A.size(0); // Get the dimension N of the square matrices

    // Create the output tensor C on the GPU, initialized to zeros, with the same options (dtype, device) as A.
    auto C = torch::zeros({N, N}, A.options());

    // CRITICAL RULE 3: Use the <<<blocks, threads>>> launch syntax
    // Calculate grid and block dimensions for the kernel launch.
    // Each block is TILE_DIM x TILE_DIM threads.
    // The grid covers the entire N x N output matrix with TILE_DIM x TILE_DIM blocks.
    dim3 block_dim(TILE_DIM, TILE_DIM);
    // Use ceil division to ensure all elements are covered, even if N is not a multiple of TILE_DIM.
    dim3 grid_dim((N + TILE_DIM - 1) / TILE_DIM, (N + TILE_DIM - 1) / TILE_DIM);

    // Launch the HIP kernel.
    // The kernel expects raw pointers to float data.
    matmul_kernel<<<grid_dim, block_dim>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N
    );

    // Check for any errors that occurred during kernel launch or execution.
    // Replaced the custom HIP_CHECK macro with TORCH_CHECK for better PyTorch integration.
    TORCH_CHECK(hipGetLastError() == hipSuccess, "HIP Kernel execution failed.");

    return C;
}
"""

# CRITICAL RULE 4: Pass your HIP source as the cpp_sources argument to load_inline
# PyTorch's load_inline uses 'extra_cuda_cflags' for GPU compilation flags,
# even when CXX is set to hipcc for AMD GPUs.
# Adjust '--offload-arch' to your specific GPU (e.g., gfx906, gfx908, gfx90a, gfx1030, gfx1100, etc.)
symmetric_matmul_hip_func = load_inline(
    name="symmetric_matmul_hip_module",
    cpp_sources=matmul_cpp_source,
    functions=["symmetric_matmul_hip"],
    verbose=True,
    extra_cuda_cflags=["-O3", "--offload-arch=gfx90a"] 
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs matrix multiplication (C = A * B)
    using a custom HIP kernel with shared memory tiling.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Store the loaded HIP function for use in forward pass.
        self.matmul_op = symmetric_matmul_hip_func.symmetric_matmul_hip
    
    def forward(self, A, B):
        """
        Performs matrix multiplication of two symmetric matrices using a custom HIP kernel.

        Args:
            A (torch.Tensor): Input matrix A, shape (N, N), symmetric.
            B (torch.Tensor): Input matrix B, shape (N, N), symmetric.

        Returns:
            torch.Tensor: Output matrix C, shape (N, N).
        """
        return self.matmul_op(A, B)

# --- Original PyTorch architecture (for context, not part of the fix) ---
class Model(nn.Module):
    """
    Simple model that performs a single matrix multiplication (C = A * B) with A and B being symmetric matrices.
    """
    def __init__(self):
        super(Model, self).__init__()
    
    def forward(self, A, B):
        """
        Performs matrix multiplication of two symmetric matrices.

        Args:
            A (torch.Tensor): Input matrix A, shape (N, N), symmetric.
            B (torch.Tensor): Input matrix B, shape (N, N), symmetric.

        Returns:
            torch.Tensor: Output matrix C, shape (N, N).
        """
        return torch.matmul(A, B)

N = 4096

def get_inputs():
    """
    Generates a pair of random symmetric matrices for testing.

    Returns:
        list: List containing two symmetric tensors A and B.
    """
    # FIX: Ensure input tensors are moved to the standard PyTorch GPU device ('cuda')
    # When using ROCm, PyTorch typically maps 'cuda' to the AMD GPU.
    A = torch.rand(N, N).to(torch.device("cuda")) # Move to CUDA device (which is HIP on ROCm)
    A = (A + A.T) / 2  # Ensure symmetry
    B = torch.rand(N, N).to(torch.device("cuda")) # Move to CUDA device (which is HIP on ROCm)
    B = (B + B.T) / 2  # Ensure symmetry
    return [A, B]

def get_init_inputs():
    """
    No specific initialization inputs needed for this model.

    Returns:
        list: Empty list.
    """
    return []