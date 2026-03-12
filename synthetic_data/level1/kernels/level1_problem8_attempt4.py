import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# HIP C++ source code for the tiled matrix multiplication kernel
matmul_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h> // Required for torch::Tensor, torch::zeros, etc.

// Define the tile dimension for shared memory usage.
// A common choice for performance is 32 or 64.
// Using 32 results in 32*32=1024 threads per block, which is often efficient.
#define TILE_DIM 32

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Thread index within the block
    int tx = threadIdx.x; // Column index within the block (0 to TILE_DIM-1)
    int ty = threadIdx.y; // Row index within the block (0 to TILE_DIM-1)

    // Block index in the grid
    int block_x = blockIdx.x; // Corresponds to N dimension of C (columns)
    int block_y = blockIdx.y; // Corresponds to M dimension of C (rows)

    // Global row and column of C that this thread is responsible for computing
    int global_row_c = block_y * TILE_DIM + ty;
    int global_col_c = block_x * TILE_DIM + tx;

    // Accumulator for the C element this thread computes
    float C_val = 0.0f;

    // Shared memory for tiles of A and B
    // Using TILE_DIM + 1 for padding to potentially mitigate bank conflicts.
    // As stores a TILE_DIM x TILE_DIM tile from A
    // Bs stores a TILE_DIM x TILE_DIM tile from B
    __shared__ float As[TILE_DIM][TILE_DIM + 1]; 
    __shared__ float Bs[TILE_DIM][TILE_DIM + 1]; 

    // Loop over the K dimension (inner dimension) in chunks of TILE_DIM
    // Each iteration processes a "slab" of A and B that contributes to the C tile.
    for (int k_step = 0; k_step < K; k_step += TILE_DIM) {
        // Load a tile from matrix A into shared memory (As)
        // Each thread loads one element from global memory.
        // A's element at (global_row_c, k_step + tx) goes into As[ty][tx]
        if (global_row_c < M && (k_step + tx) < K) {
            As[ty][tx] = A[global_row_c * K + (k_step + tx)];
        } else {
            // Pad with zeros if out of bounds to avoid reading invalid memory
            // and ensure correctness of multiplication (0 * anything = 0).
            As[ty][tx] = 0.0f; 
        }

        // Load a tile from matrix B into shared memory (Bs)
        // Each thread loads one element from global memory.
        // B's element at (k_step + ty, global_col_c) goes into Bs[ty][tx]
        if ((k_step + ty) < K && global_col_c < N) {
            Bs[ty][tx] = B[(k_step + ty) * N + global_col_c];
        } else {
            // Pad with zeros if out of bounds
            Bs[ty][tx] = 0.0f; 
        }
        
        __syncthreads(); // Synchronize to ensure all shared memory loads are complete before computation

        // Perform computation using the shared memory tiles
        // Each thread computes one element of the C tile by summing products.
        // C_val = sum(As[ty][i] * Bs[i][tx]) for i from 0 to TILE_DIM-1
        for (int i = 0; i < TILE_DIM; ++i) {
            C_val += As[ty][i] * Bs[i][tx];
        }

        __syncthreads(); // Synchronize before loading the next tile for the next k_step.
                         // Essential to ensure all threads have finished using As and Bs
                         // from the current k_step before they are overwritten.
    }

    // Write the accumulated result to global memory, but only if within bounds
    if (global_row_c < M && global_col_c < N) {
        C[global_row_c * N + global_col_c] = C_val;
    }
}

// Wrapper function to be called from PyTorch
torch::Tensor matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Input validation
    // FIX: Changed A.is_hip() to A.is_cuda() as PyTorch's C++ API uses is_cuda()
    // for both NVIDIA CUDA and AMD HIP devices when torch.cuda.is_available() is true.
    TORCH_CHECK(A.is_cuda(), "A must be a HIP tensor (or CUDA tensor in PyTorch terms)");
    TORCH_CHECK(B.is_cuda(), "B must be a HIP tensor (or CUDA tensor in PyTorch terms)");
    TORCH_CHECK(A.dim() == 2, "A must be a 2D tensor");
    TORCH_CHECK(B.dim() == 2, "B must be a 2D tensor");
    TORCH_CHECK(A.scalar_type() == torch::kFloat, "A must be float32");
    TORCH_CHECK(B.scalar_type() == torch::kFloat, "B must be float32");

    // Get dimensions from input tensors
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    TORCH_CHECK(A.size(1) == B.size(0), "Matrix dimensions mismatch for multiplication: A.K != B.K");

    // Create the output tensor C on the same device and with the same dtype as A
    // Use A.options() to ensure it's on the correct device (HIP) and has the correct dtype (float32)
    auto C = torch::zeros({M, N}, A.options());

    // Define grid and block dimensions for the kernel launch
    // Each thread block computes a TILE_DIM x TILE_DIM portion of the output C matrix.
    dim3 blockDim(TILE_DIM, TILE_DIM); // Each block has TILE_DIM x TILE_DIM threads
    dim3 gridDim(
        (N + TILE_DIM - 1) / TILE_DIM, // Number of blocks in X-direction (for N dimension, columns of C)
        (M + TILE_DIM - 1) / TILE_DIM  // Number of blocks in Y-direction (for M dimension, rows of C)
    );

    // Launch the HIP kernel using hipLaunchKernelGGL macro
    hipLaunchKernelGGL(
        matmul_kernel,
        gridDim,
        blockDim,
        0, // shared memory size (0 because shared memory is statically allocated within the kernel)
        0, // stream (0 for default stream)
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N
    );

    // Check for any errors during kernel execution
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        // If an error occurs, print it and raise a PyTorch exception
        fprintf(stderr, "HIP kernel launch failed: %s\\n", hipGetErrorString(err));
        TORCH_CHECK(false, "HIP kernel launch failed: ", hipGetErrorString(err));
    }

    return C;
}
"""

# Load the HIP C++ extension
matmul_extension = load_inline(
    name="matmul_hip_extension",
    cpp_sources=matmul_cpp_source,
    functions=["matmul_hip"],
    verbose=True,
)

class Model(nn.Module):
    """
    Simple model that performs a single matrix multiplication (C = A * B) with irregular shapes
    """
    def __init__(self):
        super(Model, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Performs matrix multiplication of A and B.

        Args:
            A: Input tensor with shape (M, K).
            B: Input tensor with shape (K, N).

        Returns:
            C: Output tensor with shape (M, N).
        """
        return torch.matmul(A, B)

class ModelNew(nn.Module):
    """
    Optimized model that performs matrix multiplication using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Store the loaded extension's function
        self.matmul_hip_func = matmul_extension.matmul_hip
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Performs matrix multiplication of A and B using the custom HIP kernel.

        Args:
            A: Input tensor with shape (M, K).
            B: Input tensor with shape (K, N).

        Returns:
            C: Output tensor with shape (M, N).
        """
        return self.matmul_hip_func(A, B)

# Define dimensions for the matrix multiplication
M = 8205
K = 2949
N = 5921

def get_inputs():
    A = torch.rand(M, K)
    B = torch.rand(K, N)
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed

# --- Test Section ---
if __name__ == "__main__":
    print("Running matrix multiplication test with custom HIP kernel...")

    # Check for HIP device availability
    if not torch.cuda.is_available():
        print("HIP device not found. Cannot run HIP kernel. Please ensure ROCm is installed and PyTorch is built with HIP support.")
        exit()
    
    # Use 'cuda' as PyTorch abstracts HIP devices as CUDA devices
    device = torch.device("cuda") 

    # Get inputs and move them to the GPU
    A_cpu, B_cpu = get_inputs()
    A_gpu = A_cpu.to(device)
    B_gpu = B_cpu.to(device)

    print(f"Input A shape: {A_gpu.shape}, device: {A_gpu.device}")
    print(f"Input B shape: {B_gpu.shape}, device: {B_gpu.device}")

    # Instantiate the custom model
    model_new = ModelNew()

    # Perform multiplication using the custom HIP kernel
    print("Executing custom HIP kernel...")
    C_hip = model_new(A_gpu, B_gpu)
    print(f"Output C_hip shape: {C_hip.shape}, device: {C_hip.device}")

    # Perform multiplication using PyTorch's built-in matmul for comparison
    print("Executing torch.matmul for comparison...")
    C_ref = torch.matmul(A_gpu, B_gpu)
    print(f"Output C_ref shape: {C_ref.shape}, device: {C_ref.device}")

    # Compare results
    tolerance = 1e-4
    if torch.allclose(C_hip, C_ref, atol=tolerance, rtol=tolerance):
        print(f"Results match between custom HIP kernel and torch.matmul within tolerance {tolerance}.")
    else:
        print("ERROR: Results DO NOT match!")
        diff = torch.abs(C_hip - C_ref)
        max_diff = torch.max(diff)
        print(f"Maximum absolute difference: {max_diff}")
        # Optionally print where differences occur
        # diff_indices = (diff > tolerance).nonzero(as_tuple=True)
        # print(f"Indices where difference exceeds tolerance: {diff_indices}")

    print("Test finished.")