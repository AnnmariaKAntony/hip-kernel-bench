import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Original PyTorch architecture (unchanged, for context)
class Model(nn.Module):
    """
    Performs batched matrix multiplication (C = A * B) where A, B, and C have the same batch dimension.
    """
    def __init__(self):
        super(Model, self).__init__()
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Performs batched matrix multiplication.

        Args:
            A: Input tensor of shape (batch_size, m, k).
            B: Input tensor of shape (batch_size, k, n).

        Returns:
            C: Output tensor of shape (batch_size, m, n).
        """
        return torch.bmm(A, B)

batch_size = 128
m = 128 * 4
k = 256 * 4
n = 512 * 4

def get_inputs():
    A = torch.rand(batch_size, m, k)
    B = torch.rand(batch_size, k, n)
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed

hip_batched_matmul_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio> // For potential debugging with printf
#include <cstdlib> // For exit (used by HIP_CHECK)

// Define a simple HIP_CHECK macro for error handling.
// This is crucial as HIP_CHECK is not a standard part of HIP or C++ and
// must be defined for compilation to succeed if used.
#define HIP_CHECK(command) do { \
    hipError_t status = command; \
    if (status != hipSuccess) { \
        fprintf(stderr, "HIP error: %s at %s:%d\\n", hipGetErrorString(status), __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

// Kernel for batched matrix multiplication C = A * B
// A: (batch_size, m, k)
// B: (batch_size, k, n)
// C: (batch_size, m, n)
__global__ void batched_matmul_kernel(const float* A, const float* B, float* C,
                                      int batch_size, int m, int k, int n) {
    // Each block is responsible for a tile of the output matrix for a specific batch.
    // Each thread within the block computes one element of the output matrix C.
    
    // Determine the batch index from the Z dimension of the grid.
    int batch_idx = blockIdx.z;

    // Calculate the row and column indices for the current thread within its batch.
    // This uses the 2D block structure (blockIdx.y, threadIdx.y) for rows
    // and (blockIdx.x, threadIdx.x) for columns.
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Perform bounds checking to ensure threads don't access out-of-bounds memory.
    // This is necessary because grid dimensions are often rounded up.
    if (batch_idx < batch_size && row < m && col < n) {
        float sum = 0.0f;
        // Compute the dot product for C[batch_idx][row][col]
        // This loop iterates 'k' times, summing products of corresponding elements
        // from A's row and B's column.
        for (int i = 0; i < k; ++i) {
            // A is (batch_size, m, k) -> A[batch_idx][row][i]
            // B is (batch_size, k, n) -> B[batch_idx][i][col]
            
            // Calculate linear indices for A and B.
            // Assuming row-major storage:
            // A[batch][r][c] = batch * (m*k) + r * k + c
            // B[batch][r][c] = batch * (k*n) + r * n + c
            float a_val = A[batch_idx * (long long)m * k + (long long)row * k + i];
            float b_val = B[batch_idx * (long long)k * n + (long long)i * n + col];
            sum += a_val * b_val;
        }
        // Store the computed sum in the output tensor C.
        // C[batch][r][c] = batch * (m*n) + r * n + c
        C[batch_idx * (long long)m * n + (long long)row * n + col] = sum;
    }
}

// C++ wrapper function to be called from Python
torch::Tensor batched_matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Input validation: Ensure tensors are on HIP device (PyTorch treats HIP as CUDA),
    // correct dimensions, and float type.
    // FIX: Changed A.is_hip() to A.is_cuda() as PyTorch's C++ API uses is_cuda() for GPU devices.
    TORCH_CHECK(A.is_cuda(), "A must be a HIP (CUDA) tensor");
    TORCH_CHECK(B.is_cuda(), "B must be a HIP (CUDA) tensor");
    TORCH_CHECK(A.dim() == 3, "A must be a 3D tensor (batch, m, k)");
    TORCH_CHECK(B.dim() == 3, "B must be a 3D tensor (batch, k, n)");
    TORCH_CHECK(A.scalar_type() == torch::kFloat, "A must be of float32 type");
    TORCH_CHECK(B.scalar_type() == torch::kFloat, "B must be of float32 type");

    // Extract dimensions from input tensors.
    int batch_size = A.size(0);
    int m = A.size(1);
    int k = A.size(2);
    int k_B = B.size(1); // k dimension for B
    int n = B.size(2);

    // Validate that batch sizes match and inner dimensions (k) match for multiplication.
    TORCH_CHECK(batch_size == B.size(0), "Batch sizes of A and B must match");
    TORCH_CHECK(k == k_B, "Inner dimensions (k) of A and B must match for multiplication");

    // Create the output tensor C with the correct shape and options (dtype, device) as A.
    auto C = torch::empty({batch_size, m, n}, A.options());

    // Get raw data pointers for kernel launch.
    const float* A_ptr = A.data_ptr<float>();
    const float* B_ptr = B.data_ptr<float>();
    float* C_ptr = C.data_ptr<float>();

    // Define thread block and grid dimensions for the kernel launch.
    // A 2D block of 16x16 threads is a common choice for matrix operations.
    // Each block will compute a 16x16 tile of the output matrix for one batch.
    const int TILE_DIM = 16; // Threads per block in X and Y dimensions
    dim3 threads(TILE_DIM, TILE_DIM); // 2D thread block (e.g., 16x16 = 256 threads)
    
    // Calculate grid dimensions:
    // gridDim.x: Number of blocks needed along the N dimension (columns)
    // gridDim.y: Number of blocks needed along the M dimension (rows)
    // gridDim.z: Number of batches (each batch gets its own set of blocks)
    dim3 blocks((n + TILE_DIM - 1) / TILE_DIM, // Ceiling division for N
                (m + TILE_DIM - 1) / TILE_DIM, // Ceiling division for M
                batch_size);                   // One grid Z-slice per batch

    // Launch the HIP kernel.
    // hipLaunchKernelGGL(kernel_name, grid_dim, block_dim, shared_mem_bytes, stream, args...)
    hipLaunchKernelGGL(batched_matmul_kernel, blocks, threads, 0, 0,
                       A_ptr, B_ptr, C_ptr, batch_size, m, k, n);
    
    // Check for any HIP errors after kernel launch. This uses the custom HIP_CHECK macro.
    HIP_CHECK(hipGetLastError());

    return C;
}
"""

# Load the HIP kernel and its wrapper function
batched_matmul_hip_extension = load_inline(
    name="batched_matmul_hip_extension",
    cpp_sources=hip_batched_matmul_cpp_source,
    functions=["batched_matmul_hip"],
    verbose=True, # Set to True to see compilation output
)

class ModelNew(nn.Module):
    """
    Performs batched matrix multiplication (C = A * B) using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Store the loaded HIP function as an attribute
        self.batched_matmul_hip_op = batched_matmul_hip_extension.batched_matmul_hip
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Performs batched matrix multiplication using the custom HIP kernel.

        Args:
            A: Input tensor of shape (batch_size, m, k).
            B: Input tensor of shape (batch_size, k, n).

        Returns:
            C: Output tensor of shape (batch_size, m, n).
        """
        # FIX: Ensure inputs are on the GPU device before passing to the kernel.
        # PyTorch uses 'cuda' as the device type string for both NVIDIA CUDA and AMD HIP GPUs.
        # The .to('cuda') method will move the tensor to the default GPU if it's on CPU,
        # or do nothing (or a fast no-op) if it's already on the GPU.
        A = A.to('cuda')
        B = B.to('cuda')
        
        # Call the custom HIP kernel function
        return self.batched_matmul_hip_op(A, B)