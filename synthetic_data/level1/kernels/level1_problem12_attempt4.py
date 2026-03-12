import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

hip_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

// HIP kernel to perform C_ij = A_i * B_ij
// This is mathematically equivalent to (torch.diag(A) @ B)
// It's an element-wise multiplication of each row of B by the corresponding element of A.
__global__ void diag_matmul_kernel(const float* A_diag, const float* B, float* C, int N, int M) {
    // Calculate a global 1D index for the output tensor C
    // Each thread processes one element of the output matrix C.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Check if the current index is within the bounds of the output tensor
    if (idx < N * M) {
        // Determine the row index.
        // For a 2D matrix stored in row-major order,
        // row = idx / M (where M is the number of columns).
        int row = idx / M;

        // Perform the element-wise multiplication: C[row, col] = A_diag[row] * B[row, col]
        // A_diag is 1D, so A_diag[row] directly gives the scalar multiplier for the current row.
        C[idx] = A_diag[row] * B[idx];
    }
}

// C++ wrapper function to launch the HIP kernel from PyTorch
torch::Tensor diag_matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure inputs are on the HIP device (GPU).
    // FIX: Using A.is_cuda() instead of A.is_hip(). On ROCm builds, torch.is_cuda() is aliased to torch.is_hip().
    // This addresses the reported runtime error where A.is_hip() might incorrectly return false in some contexts.
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "Inputs must be HIP tensors (checked with is_cuda()).");
    
    // Validate input tensor dimensions
    TORCH_CHECK(A.dim() == 1, "Tensor A must be 1-dimensional.");
    TORCH_CHECK(B.dim() == 2, "Tensor B must be 2-dimensional.");
    // Validate compatibility of dimensions for the operation
    TORCH_CHECK(A.size(0) == B.size(0), "Dimension mismatch: A.size(0) must equal B.size(0) for this operation.");
    
    // Get dimensions
    int N = A.size(0); // Size of A, and number of rows in B
    int M = B.size(1); // Number of columns in B

    // Create the output tensor C. It will have the same shape and device as B.
    // Using torch::empty instead of torch::zeros as all elements will be overwritten by the kernel.
    // A.options() correctly captures the device, dtype, and layout from A.
    auto C = torch::empty({N, M}, A.options());

    // Get raw pointers to the tensor data for the kernel launch
    const float* A_ptr = A.data_ptr<float>();
    const float* B_ptr = B.data_ptr<float>();
    float* C_ptr = C.data_ptr<float>();

    // Calculate the total number of elements in the output tensor
    int total_elements = N * M;

    // Define block and grid dimensions for a 1D kernel launch
    const int block_size = 256; // A common and efficient block size for many GPUs
    // Calculate the number of blocks needed to cover all elements
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel using hipLaunchKernelGGL for explicit HIP syntax.
    // The previous <<<>>> syntax is a CUDAism that hipcc often translates, but this is more explicit.
    hipLaunchKernelGGL(diag_matmul_kernel, dim3(num_blocks), dim3(block_size), 0, 0, A_ptr, B_ptr, C_ptr, N, M);

    // Return the resulting tensor
    return C;
}
"""

# Load the HIP kernel and its C++ wrapper function
# verbose=False to suppress compilation output unless needed for debugging
diag_matmul_module = load_inline(
    name="diag_matmul_module",
    cpp_sources=hip_kernel_source,
    functions=["diag_matmul_hip"],
    verbose=False,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication of a diagonal matrix with another matrix
    using a custom HIP kernel for improved performance on AMD GPUs.
    The operation is C = diag(A) @ B, which translates to C_ij = A_i * B_ij.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Store the loaded HIP function as a member of the module
        self.diag_matmul_op = diag_matmul_module.diag_matmul_hip
    
    def forward(self, A, B):
        """
        Performs the matrix multiplication using the custom HIP kernel.

        Args:
            A (torch.Tensor): A 1D tensor representing the diagonal of the diagonal matrix. Shape: (N,).
            B (torch.Tensor): A 2D tensor representing the second matrix. Shape: (N, M).

        Returns:
            torch.Tensor: The result of the matrix multiplication. Shape: (N, M).
        """
        # Call the custom HIP operation
        return self.diag_matmul_op(A, B)

# Original Model class (for context, not changed)
class Model(nn.Module):
    """
    Simple model that performs a matrix multiplication of a diagonal matrix with another matrix.
    C = diag(A) * B
    """
    def __init__(self):
        super(Model, self).__init__()
    
    def forward(self, A, B):
        """
        Performs the matrix multiplication.

        Args:
            A (torch.Tensor): A 1D tensor representing the diagonal of the diagonal matrix. Shape: (N,).
            B (torch.Tensor): A 2D tensor representing the second matrix. Shape: (N, M).

        Returns:
            torch.Tensor: The result of the matrix multiplication. Shape: (N, M).
        """
        return torch.diag(A) @ B

M = 4096
N = 4096

def get_inputs():
    # Input tensors are moved to 'cuda' device, which corresponds to HIP on ROCm.
    # The fix for the runtime error was in the C++ extension's device check (using is_cuda()).
    A = torch.rand(N).to('cuda')
    B = torch.rand(N, M).to('cuda')
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed