import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# The C++ source code for the HIP kernel and its PyTorch binding.
# This is renamed to `tensor_matrix_mul_hip_source` and will be passed
# to `cpp_sources` in load_inline to ensure it's compiled as device code
# using hipcc.
tensor_matrix_mul_hip_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <vector>
#include <iostream> // Required for std::cerr used in HIP_CHECK

// Helper for error checking (optional but good practice)
#define HIP_CHECK(command) {                                                \\
  hipError_t status = command;                                              \\
  if (status != hipSuccess) {                                               \\
    std::cerr << "Error: " << hipGetErrorString(status) << " at "           \\
              << __FILE__ << ":" << __LINE__ << std::endl;                  \\
    exit(EXIT_FAILURE);                                                     \\
  }                                                                         \\
}

// Kernel to perform C[b, i, j, k] = sum_l A[b, i, j, l] * B[l, k]
// This kernel assigns one output element C[b, i, j, k] to each thread.
__global__ void tensor_matrix_mul_kernel(const float* A_ptr, const float* B_ptr, float* C_ptr,
                                         long batch_size, long dim_i, long dim_j, long dim_l, long dim_k) {
    long global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total elements in the output C tensor
    long total_output_elements = batch_size * dim_i * dim_j * dim_k;

    if (global_idx < total_output_elements) {
        // Decompose global_idx back into (b, i, j, k) coordinates
        long k_idx = global_idx % dim_k;
        long temp = global_idx / dim_k;
        long j_idx = temp % dim_j;
        temp = temp / dim_j;
        long i_idx = temp % dim_i;
        long b_idx = temp / dim_i;

        float sum = 0.0f;
        // C[b, i, j, k] = sum_l A[b, i, j, l] * B[l, k]
        // A is (batch_size, dim_i, dim_j, dim_l)
        // B is (dim_l, dim_k)
        // C is (batch_size, dim_i, dim_j, dim_k)

        // Calculate the base offset for the A slice A[b_idx, i_idx, j_idx, :]
        // A is stored in row-major order: A[b][i][j][l]
        long A_base_offset = b_idx * dim_i * dim_j * dim_l +
                             i_idx * dim_j * dim_l +
                             j_idx * dim_l;

        // Calculate the output C element's linear index
        // C is stored in row-major order: C[b][i][j][k]
        long C_offset = b_idx * dim_i * dim_j * dim_k +
                        i_idx * dim_j * dim_k +
                        j_idx * dim_k +
                        k_idx;

        // Perform the dot product for the current C[b_idx, i_idx, j_idx, k_idx] element
        for (long l_idx = 0; l_idx < dim_l; ++l_idx) {
            // Access A[b_idx, i_idx, j_idx, l_idx]
            // Access B[l_idx, k_idx] -- B is stored in row-major order: B[l][k]
            sum += A_ptr[A_base_offset + l_idx] * B_ptr[l_idx * dim_k + k_idx];
        }
        C_ptr[C_offset] = sum;
    }
}

// PyTorch C++ binding function
torch::Tensor tensor_matrix_mul_hip(torch::Tensor A, torch::Tensor B) {
    // Input validation: For ROCm, PyTorch internally maps HIP devices to the CUDA backend,
    // so `is_cuda()` is the correct check for tensors on an AMD GPU.
    TORCH_CHECK(A.is_cuda(), "Input tensor A must be a HIP (CUDA) tensor.");
    TORCH_CHECK(B.is_cuda(), "Input tensor B must be a HIP (CUDA) tensor.");
    TORCH_CHECK(A.is_floating_point(), "Input tensor A must be a floating point type.");
    TORCH_CHECK(B.is_floating_point(), "Input tensor B must be a floating point type.");
    TORCH_CHECK(A.dim() == 4, "Input tensor A must be 4-dimensional (b, i, j, l).");
    TORCH_CHECK(B.dim() == 2, "Input tensor B must be 2-dimensional (l, k).");

    // Extract dimensions
    long batch_size = A.size(0);
    long dim_i = A.size(1);
    long dim_j = A.size(2);
    long dim_l_A = A.size(3); // 'l' dimension from A
    long dim_l_B = B.size(0); // 'l' dimension from B
    long dim_k = B.size(1);   // 'k' dimension from B

    // Check for dimension compatibility
    TORCH_CHECK(dim_l_A == dim_l_B, "The 'l' dimension of A and B must match for multiplication.");

    long dim_l = dim_l_A; // Use the common 'l' dimension

    // Create the output tensor C with the same options (dtype, device) as A
    torch::Tensor C = torch::empty({batch_size, dim_i, dim_j, dim_k}, A.options());

    // Get raw pointers to tensor data
    // Ensure the data_ptr is for the correct type (float in this case).
    const float* A_ptr = A.data_ptr<float>();
    const float* B_ptr = B.data_ptr<float>();
    float* C_ptr = C.data_ptr<float>();

    // Determine kernel launch configuration
    long total_output_elements = batch_size * dim_i * dim_j * dim_k;
    const int block_size = 256; // A common choice for block size, tunable for specific hardware
    long num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    hipLaunchKernelGGL(tensor_matrix_mul_kernel,
                       dim3(num_blocks), // Grid dimensions
                       dim3(block_size), // Block dimensions
                       0,                // Shared memory size in bytes (not used in this kernel)
                       0,                // HIP stream (0 for default stream)
                       A_ptr, B_ptr, C_ptr,
                       batch_size, dim_i, dim_j, dim_l, dim_k);

    HIP_CHECK(hipGetLastError()); // Check for any errors during kernel execution

    return C;
}
"""

# Load the HIP kernel as a PyTorch C++ extension.
# FIX: Changed `cuda_sources` to `cpp_sources`. For `load_inline`,
# `cpp_sources` is the generic argument for C++ code, which will be compiled
# by the CXX compiler specified in os.environ["CXX"] (which is hipcc here).
tensor_matrix_mul_module = load_inline(
    name="tensor_matrix_mul_module",
    cpp_sources=[tensor_matrix_mul_hip_source], # Corrected to cpp_sources
    functions=["tensor_matrix_mul_hip"],
    verbose=True, # Set to False for quieter compilation
)

class ModelNew(nn.Module):
    """
    Optimized model for 4D tensor-matrix multiplication using a custom HIP kernel.
    Replaces torch.einsum("bijl,lk->bijk", A, B) with a direct HIP kernel call.
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A, B):
        """
        Performs the 4D tensor-matrix multiplication C[b, i, j, k] = sum_l A[b, i, j, l] * B[l, k]
        using a custom HIP kernel.
        """
        # Call the loaded HIP function
        return tensor_matrix_mul_module.tensor_matrix_mul_hip(A, B)

# Test code (from original problem description)
b = 8
i = 256
j = 512
l = 256
k = 768

def get_inputs():
    # Ensure inputs are on the correct device for HIP.
    # .cuda() is PyTorch's device agnostic way to refer to the default GPU,
    # which maps to the AMD GPU when ROCm is active.
    A = torch.rand(b, i, j, l).cuda()
    B = torch.rand(l, k).cuda()
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed

# Example of how to use and verify (optional, for testing)
if __name__ == '__main__':
    # Original PyTorch model for comparison
    class Model(nn.Module):
        def __init__(self):
            super(Model, self).__init__()
        def forward(self, A, B):
            return torch.einsum("bijl,lk->bijk", A, B)

    # Get inputs
    inputs = get_inputs()
    A_val, B_val = inputs[0], inputs[1]

    # Run original model
    model_ref = Model().eval()
    with torch.no_grad():
        output_ref = model_ref(A_val, B_val)

    # Run optimized model
    model_new = ModelNew().eval()
    with torch.no_grad():
        output_new = model_new(A_val, B_val)

    # Verify correctness
    assert torch.allclose(output_ref, output_new, atol=1e-5, rtol=1e-5), "Outputs do not match!"
    print("Verification successful: Outputs match between original and HIP kernel implementations.")
    print(f"Output shape: {output_new.shape}")

    # Benchmark (simple timing)
    # Ensure HIP synchronization for accurate timing
    torch.hip.synchronize()
    start_event = torch.hip.Event(enable_timing=True)
    end_event = torch.hip.Event(enable_timing=True)

    iterations = 100
    start_event.record()
    for _ in range(iterations):
        _ = model_new(A_val, B_val)
    end_event.record()
    torch.hip.synchronize()
    time_ms = start_event.elapsed_time(end_event) / iterations
    print(f"Average HIP kernel execution time: {time_ms:.3f} ms")

    start_event.record()
    for _ in range(iterations):
        _ = model_ref(A_val, B_val)
    end_event.record()
    torch.hip.synchronize()
    time_ms_ref = start_event.elapsed_time(end_event) / iterations
    print(f"Average PyTorch einsum execution time: {time_ms_ref:.3f} ms")