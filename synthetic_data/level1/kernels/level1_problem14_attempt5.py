import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code
matmul_upper_triangular_cpp_source = """
#include <hip/hip_runtime.h>
#include <iostream> // Required for std::cerr
#include <cstdlib>  // Required for exit

// Define the tile dimension for shared memory usage. Common values are 16 or 32.
#define TILE_DIM 16

// Custom HIP_CHECK macro for error handling.
// The backslashes at the end of lines are crucial for multi-line macros in C/C++.
// In Python string literals, a single backslash needs to be escaped as '\\'.
#define HIP_CHECK(command) {                                                \\
    hipError_t status = command;                                            \\
    if (status != hipSuccess) {                                             \\
        std::cerr << "Error: HIP API call failed with status " << status    \\
                  << " (" << hipGetErrorString(status) << ") at "           \\
                  << __FILE__ << ":" << __LINE__ << std::endl;              \\
        exit(EXIT_FAILURE);                                                 \\
    }                                                                       \\
}

// HIP kernel for matrix multiplication of two N x N matrices.
// This kernel assumes A and B are square matrices.
// As the product of two upper triangular matrices is also an upper triangular matrix,
// no explicit 'triu' operation is needed within the kernel; the result will naturally be upper triangular.
__global__ void matmul_upper_triangular_kernel(const float* A, const float* B, float* C, int N) {
    // Block index in the grid
    int bx = blockIdx.x;
    int by = blockIdx.y;

    // Thread index within the block
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Global row and column index for the element C[C_row][C_col] that this thread will compute.
    int C_row = by * TILE_DIM + ty;
    int C_col = bx * TILE_DIM + tx;

    // Shared memory for tiles of A and B.
    // Each block loads a TILE_DIM x TILE_DIM tile from A and B into shared memory.
    __shared__ float shA[TILE_DIM][TILE_DIM];
    __shared__ float shB[TILE_DIM][TILE_DIM];

    // Accumulator for the C[C_row][C_col] element.
    float C_value = 0.0f;

    // Loop over the K dimension (inner dimension of matrix multiplication).
    // The K dimension is divided into chunks of TILE_DIM.
    for (int k_base = 0; k_base < N; k_base += TILE_DIM) {
        // Calculate global indices for loading data into shared memory.
        // Each thread loads one element.
        int A_global_row = C_row;
        int A_global_col = k_base + tx;
        int B_global_row = k_base + ty;
        int B_global_col = C_col;

        // Load a TILE_DIM x TILE_DIM tile from matrix A into shared memory (shA).
        // Each thread (tx, ty) loads one element A[A_global_row][A_global_col] into shA[ty][tx].
        // Boundary checks are included to handle cases where N is not a multiple of TILE_DIM,
        // or for edge blocks. Out-of-bounds elements are padded with zeros.
        if (A_global_row < N && A_global_col < N) {
            shA[ty][tx] = A[A_global_row * N + A_global_col];
        } else {
            shA[ty][tx] = 0.0f; // Pad with zeros if out of bounds
        }

        // Load a TILE_DIM x TILE_DIM tile from matrix B into shared memory (shB).
        // Each thread (tx, ty) loads one element B[B_global_row][B_global_col] into shB[ty][tx].
        if (B_global_row < N && B_global_col < N) {
            shB[ty][tx] = B[B_global_row * N + B_global_col];
        } else {
            shB[ty][tx] = 0.0f; // Pad with zeros if out of bounds
        }

        // Synchronize threads in the block to ensure all data is loaded into shared memory
        // before any thread starts computation using that shared data.
        __syncthreads();

        // Perform the matrix multiplication for the current tile using shared memory.
        // Each thread computes its part of the dot product for C[C_row][C_col].
        for (int k_local = 0; k_local < TILE_DIM; ++k_local) {
            C_value += shA[ty][k_local] * shB[k_local][tx];
        }

        // Synchronize threads again to ensure all computations for the current tile are
        // complete before moving to the next tile or writing out results.
        __syncthreads();
    }

    // Write the accumulated result C_value to the global output matrix C.
    // Only write if the global indices are within the bounds of the N x N matrix.
    if (C_row < N && C_col < N) {
        C[C_row * N + C_col] = C_value;
    }
}

// PyTorch C++ wrapper for the HIP kernel
torch::Tensor matmul_upper_triangular_hip(torch::Tensor A, torch::Tensor B) {
    // Input validation: Ensure tensors are 2D, square, and have matching dimensions.
    TORCH_CHECK(A.dim() == 2 && A.size(0) == A.size(1), "Tensor A must be a square 2D tensor.");
    TORCH_CHECK(B.dim() == 2 && B.size(0) == B.size(1), "Tensor B must be a square 2D tensor.");
    TORCH_CHECK(A.size(0) == B.size(0), "Matrices A and B must have the same dimension N.");
    
    // Ensure tensors are contiguous for correct pointer arithmetic in the kernel.
    TORCH_CHECK(A.is_contiguous(), "Tensor A must be contiguous.");
    TORCH_CHECK(B.is_contiguous(), "Tensor B must be contiguous.");

    int N = A.size(0);

    // Create the output tensor C on the same device as A, initialized to zeros.
    // The kernel will fill in the values. Since the product of two upper triangular
    // matrices is also upper triangular, any non-computed elements (which are implicitly 0)
    // will remain 0 from this initialization.
    auto C = torch::zeros({N, N}, A.options());

    // Define block and grid dimensions for the kernel launch.
    // Each block processes a TILE_DIM x TILE_DIM tile of the output matrix C.
    dim3 block_dims(TILE_DIM, TILE_DIM);
    dim3 grid_dims((N + TILE_DIM - 1) / TILE_DIM, (N + TILE_DIM - 1) / TILE_DIM);

    // Launch the HIP kernel.
    // A.data_ptr<float>() provides a pointer to the underlying data of the tensor.
    matmul_upper_triangular_kernel<<<grid_dims, block_dims>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N
    );

    // Check for any HIP errors that occurred during kernel execution.
    // This is useful for debugging.
    HIP_CHECK(hipGetLastError());

    return C;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
matmul_upper_triangular_op = load_inline(
    name="matmul_upper_triangular_op",
    cpp_sources=matmul_upper_triangular_cpp_source,
    functions=["matmul_upper_triangular_hip"],
    verbose=True, # Set to True to see compilation output
)

# Original PyTorch architecture (for context, not part of the fix)
class Model(nn.Module):
    """
    Simple model that performs matrix multiplication (C = A * B) for upper triangular matrices.
    """
    def __init__(self):
        super(Model, self).__init__()
    
    def forward(self, A, B):
        """
        Performs matrix multiplication for upper triangular matrices.

        Args:
            A (torch.Tensor): Upper triangular matrix of shape (N, N).
            B (torch.Tensor): Upper triangular matrix of shape (N, N).

        Returns:
            torch.Tensor: The product of A and B, also an upper triangular matrix of shape (N, N).
        """
        return torch.triu(torch.matmul(A, B))

# Optimized model class using the custom HIP kernel
class ModelNew(nn.Module):
    """
    Optimized model that performs matrix multiplication (C = A * B) for upper triangular matrices
    using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Store the loaded custom operation as a member of the module
        self.matmul_op = matmul_upper_triangular_op

    def forward(self, A, B):
        """
        Performs matrix multiplication for upper triangular matrices using the custom HIP kernel.

        Args:
            A (torch.Tensor): Upper triangular matrix of shape (N, N).
            B (torch.Tensor): Upper triangular matrix of shape (N, N).
                              These tensors are expected to be on the GPU.

        Returns:
            torch.Tensor: The product of A and B, which is also an upper triangular matrix of shape (N, N).
        """
        # Ensure inputs are float32 and on the correct device for the kernel.
        # PyTorch will handle device transfer if needed, but explicit conversion
        # can prevent unexpected behavior or performance issues.
        A = A.to(dtype=torch.float32)
        B = B.to(dtype=torch.float32)

        # Call the custom HIP operation
        return self.matmul_op.matmul_upper_triangular_hip(A, B)

# Helper functions for input generation (from original context)
N = 4096

def get_inputs():
    """
    Generates upper triangular matrices for testing.

    Returns:
        list: A list containing two upper triangular matrices of shape (N, N).
    """
    A = torch.triu(torch.rand(N, N)).to("cuda") # Ensure tensors are on GPU for HIP kernel
    B = torch.triu(torch.rand(N, N)).to("cuda") # Ensure tensors are on GPU for HIP kernel
    return [A, B]

def get_init_inputs():
    """
    No specific initialization inputs are needed for this model.

    Returns:
        list: An empty list.
    """
    return []

# Example usage (optional, for testing)
if __name__ == '__main__':
    # Initialize models
    model_ref = Model().eval().to("cuda") # Reference model on GPU
    model_new = ModelNew().eval().to("cuda") # Optimized model on GPU

    # Get inputs
    A_input, B_input = get_inputs()

    print(f"Input A shape: {A_input.shape}, dtype: {A_input.dtype}, device: {A_input.device}")
    print(f"Input B shape: {B_input.shape}, dtype: {B_input.dtype}, device: {B_input.device}")

    # Run reference model
    with torch.no_grad():
        output_ref = model_ref(A_input, B_input)
    print(f"Reference output shape: {output_ref.shape}, dtype: {output_ref.dtype}, device: {output_ref.device}")

    # Run optimized model
    with torch.no_grad():
        output_new = model_new(A_input, B_input)
    print(f"Optimized output shape: {output_new.shape}, dtype: {output_new.dtype}, device: {output_new.device}")

    # Compare results
    tolerance = 1e-5
    if torch.allclose(output_ref, output_new, atol=tolerance, rtol=tolerance):
        print(f"Outputs match within tolerance {tolerance}.")
    else:
        print(f"Outputs DO NOT match within tolerance {tolerance}.")
        diff = torch.abs(output_ref - output_new)
        print(f"Max absolute difference: {diff.max()}")
        print(f"Max relative difference: {(diff / torch.abs(output_ref)).max()}")

    # Verify output is upper triangular (if inputs were)
    # The kernel does a full matmul, but if inputs are triu, output should be too.
    # The original model explicitly uses torch.triu, so we expect its output to be perfectly triu.
    # Our kernel's output should also be effectively triu if inputs are.
    lower_tri_ref = torch.tril(output_ref, diagonal=-1)
    lower_tri_new = torch.tril(output_new, diagonal=-1)
    print(f"Reference output lower triangular part max abs value: {lower_tri_ref.abs().max()}")
    print(f"Optimized output lower triangular part max abs value: {lower_tri_new.abs().max()}")