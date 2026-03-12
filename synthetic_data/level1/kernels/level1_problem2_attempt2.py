import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for tiled matrix multiplication
# TILE_DIM is chosen to be 32, which results in 32*32 = 1024 threads per block,
# a common and often efficient block size for AMD GPUs.
# Shared memory usage per block: 2 * 32 * 32 * sizeof(float) = 8KB,
# which is well within typical limits.
hip_matmul_kernel_cpp = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cstdio> // For printf debugging, remove in production

// Define a tile dimension for shared memory
#define TILE_DIM 32

__global__ void matmul_tiled_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Block index
    int blockRow = blockIdx.y; // Row of the C-tile this block computes
    int blockCol = blockIdx.x; // Column of the C-tile this block computes

    // Thread index within the block
    int threadRow = threadIdx.y; // Local row within the C-tile
    int threadCol = threadIdx.x; // Local column within the C-tile

    // Shared memory for A and B tiles
    // __shared__ keyword places arrays in GPU's on-chip shared memory (LDS)
    __shared__ float sh_A[TILE_DIM][TILE_DIM];
    __shared__ float sh_B[TILE_DIM][TILE_DIM];

    // Accumulator for the C element this thread is responsible for
    float Cvalue = 0.0f;

    // Global row and column of C that this thread is responsible for
    int C_global_row = blockRow * TILE_DIM + threadRow;
    int C_global_col = blockCol * TILE_DIM + threadCol;

    // Loop over the K dimension (inner dimension of matrix multiplication)
    // Each iteration processes a TILE_DIM x TILE_DIM sub-matrix of A and B
    for (int k_idx = 0; k_idx < K; k_idx += TILE_DIM) {
        // Load a tile of matrix A into shared memory (sh_A)
        // Each thread loads one element.
        // Check bounds to handle cases where M or K are not multiples of TILE_DIM
        if (C_global_row < M && (k_idx + threadCol) < K) {
            sh_A[threadRow][threadCol] = A[C_global_row * K + (k_idx + threadCol)];
        } else {
            // Pad with zeros if out of bounds, effectively ignoring contributions
            sh_A[threadRow][threadCol] = 0.0f;
        }

        // Load a tile of matrix B into shared memory (sh_B)
        // Each thread loads one element.
        // Check bounds to handle cases where K or N are not multiples of TILE_DIM
        if ((k_idx + threadRow) < K && C_global_col < N) {
            sh_B[threadRow][threadCol] = B[(k_idx + threadRow) * N + C_global_col];
        } else {
            // Pad with zeros if out of bounds
            sh_B[threadRow][threadCol] = 0.0f;
        }

        // Synchronize threads: ensure all threads in the block have loaded their data
        // into shared memory before proceeding with computation.
        __syncthreads();

        // Perform the dot product for the current tile
        // Each thread calculates its contribution to Cvalue by iterating through the tile
        for (int t = 0; t < TILE_DIM; ++t) {
            Cvalue += sh_A[threadRow][t] * sh_B[t][threadCol];
        }

        // Synchronize threads: ensure all threads have finished their computation for
        // the current tile before loading the next tile from global memory.
        __syncthreads();
    }

    // Write the final accumulated Cvalue to global memory
    // Check bounds to ensure we don't write out of the C matrix dimensions
    if (C_global_row < M && C_global_col < N) {
        C[C_global_row * N + C_global_col] = Cvalue;
    }
}

// C++ wrapper function to be called from PyTorch
torch::Tensor matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure inputs are contiguous for correct pointer arithmetic
    // (PyTorch tensors are typically row-major)
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    // Basic dimension checks
    TORCH_CHECK(A.dim() == 2, "A must be a 2D tensor");
    TORCH_CHECK(B.dim() == 2, "B must be a 2D tensor");
    TORCH_CHECK(A.size(1) == B.size(0), "Inner dimensions (K) must match for matrix multiplication");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "Input tensor A must be float32");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "Input tensor B must be float32");

    // Create the output tensor C on the device, with the same options (dtype, device) as A
    auto C = torch::empty({M, N}, A.options());

    // Get raw data pointers for kernel launch
    const float* A_ptr = A.data_ptr<float>();
    const float* B_ptr = B.data_ptr<float>();
    float* C_ptr = C.data_ptr<float>();

    // Define block and grid dimensions for the kernel launch
    // Each thread block will compute a TILE_DIM x TILE_DIM sub-matrix of C
    dim3 blockDim(TILE_DIM, TILE_DIM);
    // Grid dimensions: (num_blocks_N, num_blocks_M)
    dim3 gridDim((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);

    // Launch the HIP kernel
    hipLaunchKernelGGL(matmul_tiled_kernel, gridDim, blockDim, 0, 0, A_ptr, B_ptr, C_ptr, M, K, N);

    // Check for any errors during kernel execution
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "HIP kernel launch error: %s\\n", hipGetErrorString(err));
        TORCH_CHECK(false, "HIP kernel failed: ", hipGetErrorString(err));
    }
    
    return C;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
# This compiles the C++ and HIP code and makes the `matmul_hip` function available in Python.
hip_matmul_extension = load_inline(
    name="hip_matmul_extension",
    cpp_sources=hip_matmul_kernel_cpp,
    functions=["matmul_hip"],
    verbose=True,
    # extra_hip_cflags=["-O3", "-std=c++17"], # Optional: add compiler flags
)

class ModelNew(nn.Module):
    """
    Optimised model that performs matrix multiplication using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Store the loaded HIP function as a member of the module
        self.hip_matmul = hip_matmul_extension.matmul_hip
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor: # FIX: Changed torch::Tensor to torch.Tensor
        """
        Performs matrix multiplication using the custom HIP kernel.

        Args:
            A: Input tensor of shape (M, K).
            B: Input tensor of shape (K, N).

        Returns:
            Output tensor of shape (M, N).
        """
        # Call the custom HIP matrix multiplication function
        return self.hip_matmul(A, B)

# The following functions are for compatibility with the original problem statement's
# input generation and are not part of the ModelNew definition itself.
M = 1024 * 2
K = 4096 * 2
N = 2048 * 2

def get_inputs():
    A = torch.rand(M, K, device='cuda') # Ensure tensors are on GPU
    B = torch.rand(K, N, device='cuda') # Ensure tensors are on GPU
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed