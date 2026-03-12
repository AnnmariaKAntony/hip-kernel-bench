import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matvec_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio> // For printf in case of debugging, though generally avoid in kernels

// Kernel for matrix-vector multiplication C = A * B
// A: M x K matrix (row-major)
// B: K x 1 vector (treated as a 1D array of K elements)
// C: M x 1 output vector (treated as a 1D array of M elements)
//
// This kernel uses a parallel reduction strategy.
// Each thread block computes one element of the output vector C.
// Threads within a block cooperate to sum up the K elements.
__global__ void matvec_kernel(const float* A, const float* B, float* C, int M, int K) {
    // Each block computes one element of the output vector C.
    // blockIdx.x directly maps to the row index `m_idx` in matrix A and the element index in C.
    int m_idx = blockIdx.x;

    // Check if the current blockIdx.x corresponds to a valid row in M.
    // This is important if num_blocks > M (though here num_blocks = M).
    if (m_idx < M) {
        // Declare dynamically allocated shared memory for reduction.
        // The size is passed during kernel launch (shared_mem_bytes).
        extern __shared__ float sdata[];

        float thread_partial_sum = 0.0f;
        // Each thread in the block computes a partial sum for the same C[m_idx]
        // by iterating over a strided subset of K.
        // This distributes the work of summing K elements across threads in the block.
        for (int k_idx = threadIdx.x; k_idx < K; k_idx += blockDim.x) {
            thread_partial_sum += A[m_idx * K + k_idx] * B[k_idx];
        }

        // Store the thread's partial sum in shared memory.
        sdata[threadIdx.x] = thread_partial_sum;
        __syncthreads(); // Ensure all partial sums are written to shared memory before reduction begins.

        // Perform parallel reduction in shared memory.
        // This loop aggregates the partial sums from all threads in the block.
        // It's a common pattern for warp-aware reduction.
        // The loop runs for log2(blockDim.x) iterations.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                sdata[threadIdx.x] += sdata[threadIdx.x + s];
            }
            __syncthreads(); // Synchronize threads after each reduction step.
                             // This is crucial to ensure correct accumulation.
        }

        // The final sum for C[m_idx] is now in sdata[0].
        // Only the first thread (threadIdx.x == 0) in the block writes the result to global memory.
        if (threadIdx.x == 0) {
            C[m_idx] = sdata[0];
        }
    }
}

// C++ wrapper function to expose the HIP kernel to PyTorch
torch::Tensor matvec_hip(torch::Tensor A_tensor, torch::Tensor B_tensor) {
    // Ensure input tensors are on the correct device (HIP/CUDA) and are contiguous.
    // Contiguity simplifies indexing in the kernel.
    TORCH_CHECK(A_tensor.is_cuda(), "A must be a CUDA tensor.");
    TORCH_CHECK(B_tensor.is_cuda(), "B must be a CUDA tensor.");
    TORCH_CHECK(A_tensor.is_contiguous(), "A must be contiguous.");
    TORCH_CHECK(B_tensor.is_contiguous(), "B must be contiguous.");
    TORCH_CHECK(A_tensor.dtype() == torch::kFloat32, "A must be float32.");
    TORCH_CHECK(B_tensor.dtype() == torch::kFloat32, "B must be float32.");

    // Get dimensions from the input tensors.
    // A_tensor is (M, K)
    // B_tensor is (K, 1)
    int M = A_tensor.size(0);
    int K = A_tensor.size(1);

    // Verify dimensions for matrix-vector multiplication validity.
    TORCH_CHECK(B_tensor.size(0) == K, "Dimension mismatch: B's first dimension must match A's second dimension.");
    TORCH_CHECK(B_tensor.size(1) == 1, "Dimension mismatch: B must be a column vector (K, 1).");

    // Create the output tensor C with shape (M, 1).
    // It will be allocated on the same device as inputs and have the same data type.
    auto C_tensor = torch::empty({M, 1}, A_tensor.options());

    // Get raw pointers to the tensor data.
    const float* A_ptr = A_tensor.data_ptr<float>();
    const float* B_ptr = B_tensor.data_ptr<float>();
    float* C_ptr = C_tensor.data_ptr<float>();

    // Define kernel launch parameters.
    // Each block computes one element of C. So, num_blocks = M.
    // block_size determines the number of threads per block used for reduction.
    const int block_size = 256; // A common and efficient block size for parallel reduction.
    int num_blocks = M;         // One block per output element C[m_idx].

    // Calculate shared memory size needed for the reduction.
    // It must be block_size * sizeof(float) to hold all partial sums for reduction.
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel.
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    hipLaunchKernelGGL(matvec_kernel, dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0,
                       A_ptr, B_ptr, C_ptr, M, K);

    // It's good practice to check for HIP errors, especially during development.
    // hipError_t err = hipGetLastError();
    // if (err != hipSuccess) {
    //     fprintf(stderr, "HIP kernel launch failed: %s\\n", hipGetErrorString(err));
    //     // In a production setting, you might throw an exception or handle more gracefully.
    // }

    return C_tensor;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
matvec_hip_extension = load_inline(
    name="matvec_extension",
    cpp_sources=matvec_cpp_source,
    functions=["matvec_hip"],
    verbose=True,
    # extra_hip_cflags=["-O3"] # Optional: Add optimization flags if needed
)

class ModelNew(nn.Module):
    """
    Optimised model that performs matrix-vector multiplication (C = A * B)
    using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Store the loaded HIP function as a member of the module
        self.matvec_op = matvec_hip_extension.matvec_hip
    
    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """
        Performs matrix-vector multiplication using the custom HIP kernel.

        Args:
            A: Input matrix of shape (M, K).
            B: Input vector of shape (K, 1).

        Returns:
            Output vector of shape (M, 1).
        """
        # Call the custom HIP operation
        return self.matvec_op(A, B)