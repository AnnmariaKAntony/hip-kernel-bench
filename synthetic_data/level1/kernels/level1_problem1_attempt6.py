import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for matrix multiplication using shared memory tiling
matmul_hip_cpp_source = """
#include <hip/hip_runtime.h>
#include <iostream> 

// TILE_DIM defines the size of the square tile processed by each thread block.
// A common choice is 16 or 32. Larger tiles might increase shared memory usage
// but reduce global memory accesses per element.
#define TILE_DIM 16

__global__ void matmul_hip_kernel(const float* A, const float* B, float* C, int N) {
    // Each thread block is TILE_DIM x TILE_DIM threads.
    // It computes a TILE_DIM x TILE_DIM tile of the output matrix C.

    // Global row and column for the current C element this block is working on.
    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Thread row and column within the block.
    int threadRow = threadIdx.y;
    int threadCol = threadIdx.x;

    // Global row and column for the C element this specific thread is responsible for.
    int C_global_row = blockRow * TILE_DIM + threadRow;
    int C_global_col = blockCol * TILE_DIM + threadCol;

    // Accumulator for the C[C_global_row][C_global_col] element.
    float Cvalue = 0.0f;

    // Shared memory for tiles of A and B.
    // These tiles are loaded from global memory and reused by all threads in the block.
    // The size of these arrays must be known at compile time.
    __shared__ float As[TILE_DIM][TILE_DIM];
    __shared__ float Bs[TILE_DIM][TILE_DIM];

    // Iterate over the K dimension (N) in steps of TILE_DIM.
    // Each step processes a TILE_DIM x TILE_DIM sub-block to compute the inner product.
    // The loop iterates `ceil(N / TILE_DIM)` times.
    for (int k_idx = 0; k_idx < (N + TILE_DIM - 1) / TILE_DIM; ++k_idx) {
        // Calculate global column for A and global row for B for the current tile.
        // These are the K-dimension indices.
        int A_global_col_load = k_idx * TILE_DIM + threadCol;
        int B_global_row_load = k_idx * TILE_DIM + threadRow;

        // Load a tile from matrix A into shared memory As.
        // As[threadRow][threadCol] corresponds to A[C_global_row][A_global_col_load].
        if (C_global_row < N && A_global_col_load < N) {
            As[threadRow][threadCol] = A[C_global_row * N + A_global_col_load];
        } else {
            As[threadRow][threadCol] = 0.0f; // Pad with zeros if out of bounds
        }

        // Load a tile from matrix B into shared memory Bs.
        // Bs[threadRow][threadCol] corresponds to B[B_global_row_load][C_global_col].
        // Note: B is accessed with threadRow as its row index and threadCol as its column index
        // within the tile, which corresponds to B[B_global_row_load][C_global_col] in global memory.
        if (B_global_row_load < N && C_global_col < N) {
            Bs[threadRow][threadCol] = B[B_global_row_load * N + C_global_col];
        } else {
            Bs[threadRow][threadCol] = 0.0f; // Pad with zeros if out of bounds
        }

        // Synchronize all threads in the block to ensure both tiles are fully loaded
        // before any thread starts using them for computation.
        __syncthreads();

        // Perform the dot product for the current tile.
        // Each thread computes its contribution to Cvalue by summing TILE_DIM products.
        // As[threadRow][i] accesses elements in the current row of As.
        // Bs[i][threadCol] accesses elements in the current column of Bs.
        for (int i = 0; i < TILE_DIM; ++i) {
            Cvalue += As[threadRow][i] * Bs[i][threadCol];
        }

        // Synchronize all threads in the block before the next iteration
        // to ensure all computations for the current tiles are complete
        // and shared memory is ready for the next tile loads.
        __syncthreads();
    }

    // Write the accumulated Cvalue to the global memory location for C[C_global_row][C_global_col].
    if (C_global_row < N && C_global_col < N) {
        C[C_global_row * N + C_global_col] = Cvalue;
    }
}

// PyTorch C++ wrapper for the HIP kernel
// The C_out tensor is passed as an argument from Python.
torch::Tensor matmul_hip(torch::Tensor A, torch::Tensor B, torch::Tensor C_out) {
    // Ensure inputs are on the GPU device. PyTorch's .to(torch::kCUDA)
    // correctly maps to the available device type (HIP for ROCm, CUDA for NVIDIA).

    // FIX: Use is_cuda() and kCUDA for broader compatibility. PyTorch often
    // maps CUDA calls to HIP for ROCm devices.
    if (!A.is_cuda()) {
        A = A.to(torch::kCUDA);
    }
    if (!B.is_cuda()) {
        B = B.to(torch::kCUDA);
    }
    if (!C_out.is_cuda()) {
        C_out = C_out.to(torch::kCUDA);
    }

    // Get the matrix dimension N (assuming square matrices A and B of size N x N).
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "Inputs must be 2D matrices.");
    TORCH_CHECK(A.size(0) == A.size(1) && B.size(0) == B.size(1) && A.size(0) == B.size(0),
                "Inputs must be square matrices of the same dimension.");
    TORCH_CHECK(C_out.dim() == 2 && C_out.size(0) == A.size(0) && C_out.size(1) == A.size(1),
                "Output tensor C_out must have the same dimensions as A.");

    int N = A.size(0);

    // Define block and grid dimensions for kernel launch.
    // Block size: TILE_DIM x TILE_DIM threads.
    dim3 block_dim(TILE_DIM, TILE_DIM);
    // Grid size: (N/TILE_DIM) x (N/TILE_DIM) blocks.
    // Use ceil division to ensure all matrix elements are covered, even if N is not a multiple of TILE_DIM.
    dim3 grid_dim((N + TILE_DIM - 1) / TILE_DIM, (N + TILE_DIM - 1) / TILE_DIM);

    // Launch the HIP kernel.
    // The arguments are: kernel function, grid dimensions, block dimensions, shared memory bytes (0 for static),
    // stream (hipStream_t(0) for default), and kernel arguments.
    hipLaunchKernelGGL(matmul_hip_kernel, grid_dim, block_dim, 0, hipStream_t(0),
                       A.data_ptr<float>(), B.data_ptr<float>(), C_out.data_ptr<float>(), N);

    return C_out;
}
"""

# Load the HIP kernel and its Python wrapper
matmul_custom = load_inline(
    name="matmul_hip_extension",
    cpp_sources=matmul_hip_cpp_source,
    functions=["matmul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a single square matrix multiplication (C = A * B)
    using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Store the loaded custom matrix multiplication function
        self.matmul_hip_func = matmul_custom.matmul_hip
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Performs the matrix multiplication using the custom HIP kernel.

        Args:
            A (torch.Tensor): Input matrix A of shape (N, N).
            B (torch.Tensor): Input matrix B of shape (N, N).

        Returns:
            torch.Tensor: Output matrix C of shape (N, N).
        """
        # Ensure inputs are on the GPU for the custom kernel to run efficiently
        # Use .to("cuda") which PyTorch maps to the ROCm/HIP device if available
        if not A.is_cuda:
            A = A.to("cuda")
        if not B.is_cuda:
            B = B.to("cuda")
            
        # FIX: Create the output tensor C on the CPU first, then move it to the GPU.
        # This works around the 'aten::empty_strided' error encountered when creating
        # it directly on the HIP backend, as that operator might not be fully
        # implemented or exposed for HIP in certain PyTorch builds.
        # The kernel initializes `Cvalue` to 0.0f, so `empty` is appropriate.
        C = torch.empty(A.shape, dtype=A.dtype, device="cpu").to("cuda")

        # Pass A, B, and the pre-allocated output tensor C to the custom HIP function.
        return self.matmul_hip_func(A, B, C)

# N is provided in the original problem description
N = 2048 * 2

def get_inputs():
    # Ensure inputs are on the GPU for the custom kernel to run efficiently
    # Use .to("cuda") which PyTorch maps to the ROCm/HIP device if available
    A = torch.rand(N, N).to("cuda")
    B = torch.rand(N, N).to("cuda")
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed