import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code
hip_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs

// Fused kernel for scaling and residual addition.
// It computes: output[idx] = (input[idx] * scaling_factor) + input[idx]
__global__ void fused_scale_residual_add_kernel(const float* input, float* output,
                                                float scaling_factor, int total_elements) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        // Equivalent to: x = x * scaling_factor; x = x + original_x;
        // where original_x is the value before scaling.
        output[idx] = (val * scaling_factor) + val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_scale_residual_add_hip(torch::Tensor input, float scaling_factor) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");

    // Get the total number of elements in the input tensor
    int total_elements = input.numel();
    
    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_scale_residual_add_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        scaling_factor,              // Scalar value for scaling
        total_elements               // Total number of elements to process
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_scale_residual_add_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_scale_residual_add_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication, then a fused
    scaling and residual addition using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, scaling_factor):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.matmul = nn.Linear(in_features, out_features).cuda()
        self.scaling_factor = scaling_factor
        # Store a reference to the fused HIP kernel function
        self.fused_scale_residual_add = fused_ops.fused_scale_residual_add_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the matrix multiplication
        # Output shape: (batch_size, out_features)
        matmul_output = self.matmul(x)

        # 2. Call the fused HIP kernel for scaling and residual addition
        # The original PyTorch code was:
        # original_x = matmul_output.clone().detach()
        # x_scaled = matmul_output * self.scaling_factor
        # x_final = x_scaled + original_x
        # Our fused kernel computes (matmul_output * scaling_factor) + matmul_output directly.
        final_output = self.fused_scale_residual_add(matmul_output, self.scaling_factor)
        
        return final_output

# --- Original PyTorch architecture (for reference, not part of the output) ---
# import torch
# import torch.nn as nn

# class Model(nn.Module):
#     """
#     A model that performs a matrix multiplication, scaling, and residual addition.
#     """
#     def __init__(self, in_features, out_features, scaling_factor):
#         super(Model, self).__init__()
#         self.matmul = nn.Linear(in_features, out_features)
#         self.scaling_factor = scaling_factor

#     def forward(self, x):
#         x = self.matmul(x)
#         original_x = x.clone().detach() # Store the result of matmul
#         x = x * self.scaling_factor # Scale the matmul result
#         x = x + original_x # Add the original matmul result back
#         return x

# batch_size = 16384
# in_features = 4096
# out_features = 4096
# scaling_factor = 0.5

# def get_inputs():
#     return [torch.rand(batch_size, in_features)]

# def get_init_inputs():
#     return [in_features, out_features, scaling_factor]