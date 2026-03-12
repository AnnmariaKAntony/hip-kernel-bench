import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code
hip_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs
#include <cmath>             // For expf, tanhf, sqrtf
#include <algorithm>         // For fmaxf, fminf

// Define M_PI if not already defined (common in math libraries)
#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

// Fused kernel for element-wise addition, Swish, Tanh, GELU (approximation), and Hardtanh activations.
// This kernel operates element-wise on the input tensor.
__global__ void fused_activations_kernel(
    const float* input,
    const float* add_value_param,
    float* output,
    int total_elements,
    int out_features_dim, // Corresponds to M in (N, M), used for indexing add_value_param
    float hardtanh_min,
    float hardtanh_max) {

    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // 1. Add self.add_value
        // add_value_param has shape (out_features_dim,), input has shape (batch_size, out_features_dim)
        // idx % out_features_dim provides the column index for broadcasting add_value_param
        val += add_value_param[idx % out_features_dim];

        // 2. Swish activation: x * sigmoid(x)
        // sigmoid(x) = 1 / (1 + exp(-x))
        val = val * (1.0f / (1.0f + expf(-val)));

        // 3. Tanh activation
        val = tanhf(val);

        // 4. GELU activation (fast approximation)
        // Approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        const float k_gelu = 0.044715f;
        float gelu_term = sqrtf(2.0f / M_PI) * (val + k_gelu * val * val * val);
        val = 0.5f * val * (1.0f + tanhf(gelu_term));

        // 5. Hardtanh activation: clamp(x, min_val, max_val)
        val = fmaxf(hardtanh_min, fminf(hardtanh_max, val));
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_activations_hip(
    torch::Tensor input,
    torch::Tensor add_value_param_tensor,
    float hardtanh_min,
    float hardtanh_max) {

    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(add_value_param_tensor.is_cuda(), "add_value_param_tensor must be on GPU");
    TORCH_CHECK(add_value_param_tensor.is_floating_point(), "add_value_param_tensor must be a floating-point type");
    TORCH_CHECK(add_value_param_tensor.dtype() == torch::kFloat32, "add_value_param_tensor must be float32");
    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2-dimensional (batch_size, out_features)");
    TORCH_CHECK(add_value_param_tensor.dim() == 1, "add_value_param_tensor must be 1-dimensional (out_features,)");
    TORCH_CHECK(input.size(1) == add_value_param_tensor.size(0),
                "Input's second dimension must match add_value_param_tensor's dimension for broadcasting");

    // Get the total number of elements in the input tensor
    int total_elements = input.numel();
    int out_features_dim = input.size(1); // M from (N, M)

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_activations_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input.data_ptr<float>(),             // Pointer to input data
                       add_value_param_tensor.data_ptr<float>(), // Pointer to add_value_param data
                       output.data_ptr<float>(),            // Pointer to output data
                       total_elements,                      // Total number of elements to process
                       out_features_dim,                    // Dimension for add_value_param indexing
                       hardtanh_min,                        // Hardtanh min_val
                       hardtanh_max                         // Hardtanh max_val
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_activations_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_activations_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication, then a fused
    addition, Swish, Tanh, GELU, and Hardtanh activation functions using a custom HIP kernel.
    """
    def __init__(self, in_features, out_features, add_value_shape):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.matmul = nn.Linear(in_features, out_features).cuda()
        self.add_value = nn.Parameter(torch.randn(add_value_shape)).cuda() # Ensure parameter is on GPU
        # Store a reference to the fused HIP kernel function
        self.fused_activations_op = fused_ops.fused_activations_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the matrix multiplication
        # Output shape: (batch_size, out_features)
        x = self.matmul(x)

        # 2. Call the fused HIP kernel for the sequence of operations:
        #    x = x + self.add_value
        #    x = torch.sigmoid(x) * x # Swish
        #    x = torch.tanh(x)
        #    x = torch.nn.functional.gelu(x) # GELU
        #    x = torch.nn.functional.hardtanh(x, min_val=-1, max_val=1) # Hardtanh
        x = self.fused_activations_op(x, self.add_value, -1.0, 1.0)
        
        return x