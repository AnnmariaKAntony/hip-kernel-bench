import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel and C++ wrapper
hardtanh_hip_source = """
#include <hip/hip_runtime.h>
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h> // For c10::hip::getCurrentHIPStream()

// HIP kernel for HardTanh
__global__ void hardtanh_kernel(const float* input, float* output, float min_val, float max_val, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = fmaxf(min_val, fminf(input[idx], max_val));
    }
}

// C++ wrapper function for PyTorch
torch::Tensor hardtanh_hip(torch::Tensor input, float min_val, float max_val) {
    // FIX: Changed AT_ASSERTM from input.is_hip() to input.is_cuda().
    // On ROCm, PyTorch tensors created with device='cuda' are recognized by input.is_cuda(),
    // and this check is more robust for load_inline extensions even when the backend is HIP.
    AT_ASSERTM(input.is_cuda(), "input must be a GPU tensor (run on 'cuda' device)");
    AT_ASSERTM(input.dtype() == torch::kFloat, "input must be float32");

    // Ensure input is contiguous. If not, make a contiguous copy.
    // This is important for kernels that expect linear memory access.
    torch::Tensor input_contiguous = input.contiguous();

    // Create output tensor with the same shape and type as input
    torch::Tensor output = torch::empty_like(input_contiguous);

    int num_elements = input_contiguous.numel();

    // Get data pointers
    const float* input_data = input_contiguous.data_ptr<float>();
    float* output_data = output.data_ptr<float>();

    // Determine launch configuration
    const int block_size = 256;
    const int num_blocks = (num_elements + block_size - 1) / block_size;

    // Launch the kernel
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hardtanh_kernel<<<num_blocks, block_size, 0, stream>>>(input_data, output_data, min_val, max_val, num_elements);
    // In a production environment, proper error checking should be implemented, e.g., by checking
    // hipGetLastError() and throwing an exception if it returns an error code.
    // For this exercise, we omit explicit hipGetLastError() checks to avoid potential compilation issues
    // with custom macros and focus on the primary correctness fix.

    return output;
}
"""

# Load the HIP kernel
hardtanh_hip_module = load_inline(
    name="hardtanh_hip_module",
    cpp_sources=hardtanh_hip_source,
    functions=["hardtanh_hip"],
    verbose=False, # Set to True for debugging compilation issues
    # extra_hip_cflags=["-O3"] # Optional: Add optimization flags
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a HardTanh activation using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        # Store the loaded HIP function
        self.hardtanh_op = hardtanh_hip_module.hardtanh_hip
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies HardTanh activation to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with HardTanh applied, same shape as input.
        """
        # The min_val and max_val are fixed at -1. and 1. as per the original model
        return self.hardtanh_op(x, -1.0, 1.0)

batch_size = 4096
dim = 393216

def get_inputs():
    # Ensure inputs are on GPU for HIP kernel by moving to 'cuda' (which maps to HIP on ROCm)
    x = torch.rand(batch_size, dim, device='cuda') 
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed