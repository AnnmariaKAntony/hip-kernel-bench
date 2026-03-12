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
#include <cmath>             // For expf

// Fused kernel for Swish activation (x * sigmoid(x)) and element-wise bias addition.
// This kernel operates on a 2D tensor (N, M) and a 1D bias (M).
// The bias is broadcast across the N dimension.
__global__ void fused_swish_bias_add_kernel(const float* input, const float* bias, float* output, int N, int M) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < N * M) {
        float val = input[idx];
        
        // Swish activation: x * sigmoid(x)
        // sigmoid(x) = 1 / (1 + exp(-x))
        float sigmoid_val = 1.0f / (1.0f + expf(-val));
        val = val * sigmoid_val;
        
        // Element-wise bias addition.
        // The bias tensor is 1D with size M. For a flattened index 'idx',
        // the corresponding column index 'm' is 'idx % M'.
        val = val + bias[idx % M];
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_swish_bias_add_hip(torch::Tensor input, torch::Tensor bias) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias tensor must be float32");
    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2-dimensional (N, M)");
    TORCH_CHECK(bias.dim() == 1, "Bias tensor must be 1-dimensional (M)");
    TORCH_CHECK(input.size(1) == bias.size(0), "Input's second dimension (M) must match bias's dimension");

    // Get dimensions of the input tensor
    int N = input.size(0); // batch_size
    int M = input.size(1); // out_features
    int total_elements = N * M;

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_swish_bias_add_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       bias.data_ptr<float>(),      // Pointer to bias data
                       output.data_ptr<float>(),    // Pointer to output data
                       N, M                         // Dimensions passed to the kernel
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_swish_bias_add_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_swish_bias_add_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (nn.Linear),
    then a fused Swish activation and bias addition using a custom HIP kernel,
    followed by Group Normalization.
    """
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.matmul = nn.Linear(in_features, out_features).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        # Initialize GroupNorm and move to GPU
        self.group_norm = nn.GroupNorm(num_groups, out_features).cuda()

        # Store a reference to the fused HIP operation
        self.fused_swish_bias_add_op = fused_ops.fused_swish_bias_add_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Matrix multiplication
        x = self.matmul(x) # Output shape: (batch_size, out_features)

        # 2. Fused Swish activation and bias addition
        # The output of matmul (x) is (batch_size, out_features).
        # The bias is (out_features,). The kernel handles broadcasting.
        x = self.fused_swish_bias_add_op(x, self.bias)

        # 3. Group Normalization
        x = self.group_norm(x)
        
        return x