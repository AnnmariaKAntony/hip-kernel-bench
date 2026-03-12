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
#include <cmath>             // For expf, logf, tanhf, fmaxf, fminf

// Hardtanh parameters (default in PyTorch: min_val=-1.0, max_val=1.0)
#define HARDTANH_MIN_VAL -1.0f
#define HARDTANH_MAX_VAL 1.0f

// Softplus function (helper for Mish)
__device__ float softplus_func(float x) {
    return logf(1.0f + expf(x));
}

// Mish activation function
__device__ float mish_func(float x) {
    // Mish(x) = x * tanh(softplus(x))
    return x * tanhf(softplus_func(x));
}

// Fused kernel for BiasAdd, Hardtanh, and Mish
// This kernel operates element-wise across the entire input tensor.
__global__ void fused_bias_hardtanh_mish_kernel(
    const float* input, // Input tensor data (output of nn.Linear)
    const float* bias,  // Bias tensor data (1D, to be broadcast)
    float* output,      // Output tensor data
    int N,              // Batch size (first dimension of input)
    int M               // out_features (second dimension of input, also bias length)
) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    // Check if the thread index is within the bounds of the total elements
    if (idx < N * M) {
        float val = input[idx];
        
        // 1. Add bias
        // The bias tensor is 1D (M,). It needs to be broadcast across the N dimension.
        // For a flattened index 'idx' in a (N, M) tensor, the column index is 'idx % M'.
        val += bias[idx % M];

        // 2. Apply Hardtanh: max(min(x, max_val), min_val)
        val = fmaxf(HARDTANH_MIN_VAL, fminf(val, HARDTANH_MAX_VAL));

        // 3. Apply Mish activation
        val = mish_func(val);
        
        // Store the result in the output tensor
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_bias_hardtanh_mish_hip(
    torch::Tensor input,
    torch::Tensor bias
) {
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
    hipLaunchKernelGGL(fused_bias_hardtanh_mish_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // No shared memory, default stream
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
    name="fused_bias_hardtanh_mish_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_bias_hardtanh_mish_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM (nn.Linear), then a fused BiasAdd,
    Hardtanh, and Mish activation using a custom HIP kernel, followed by GroupNorm.
    """
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super(ModelNew, self).__init__()
        # Initialize nn.Linear and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        # Initialize GroupNorm and move it to the GPU
        self.groupnorm = nn.GroupNorm(num_groups=num_groups, num_channels=out_features).cuda()

        # Store a reference to the fused HIP operation
        self.fused_bias_hardtanh_mish_op = fused_ops.fused_bias_hardtanh_mish_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (GEMM + internal bias of nn.Linear)
        x = self.gemm(x) # Output shape: (batch_size, out_features)

        # 2. Call the fused HIP kernel for external BiasAdd, Hardtanh, and Mish
        # This replaces:
        # x = x + self.bias
        # x = self.hardtanh(x)
        # x = self.mish(x)
        x = self.fused_bias_hardtanh_mish_op(x, self.bias)
        
        # 3. Perform GroupNorm
        x = self.groupnorm(x)
        
        return x