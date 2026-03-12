import torch
import torch.nn as nn
import os
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code
hip_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs

// Fused kernel for bias addition and ReLU activation
// This kernel takes the output of a GEMM operation (N, M),
// a 1D bias tensor (M), adds the bias element-wise (broadcasting across N),
// and then applies the ReLU activation, all in a single pass.
__global__ void fused_bias_add_relu_kernel(const float* input, const float* bias, float* output, int N, int M) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    // Check if the thread index is within the bounds of the total elements
    if (idx < N * M) {
        float val = input[idx];
        
        // Determine the column index (m) from the flattened index (idx).
        // For a 2D tensor (N, M) flattened row-major, the column index is idx % M.
        int col_idx = idx % M;
        
        // Add the corresponding bias value. PyTorch's broadcasting of (M,) bias to (N, M)
        // means bias[m] is added to every element in column m.
        val = val + bias[col_idx];
        
        // Apply ReLU activation (max(0, val))
        val = (val > 0.0f) ? val : 0.0f;
        
        // Store the result in the output tensor
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_bias_add_relu_hip(torch::Tensor input, torch::Tensor bias) {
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
    fused_bias_add_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        bias.data_ptr<float>(),      // Pointer to bias data (will be indexed by column)
        output.data_ptr<float>(),    // Pointer to output data
        N, M                         // Dimensions passed to the kernel
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_bias_add_relu_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_bias_add_relu_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (nn.Linear),
    then a fused bias addition and ReLU activation using a custom HIP kernel.
    """
    def __init__(self, in_features, out_features, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the linear layer (without bias, as we'll add it fused) and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features, bias=False).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()

        # Store a reference to the fused HIP operation
        self.fused_bias_add_relu_op = fused_ops.fused_bias_add_relu_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Matrix multiplication (GEMM)
        x = self.gemm(x) # Output shape: (batch_size, out_features)

        # 2. Fused bias addition and ReLU activation using the custom HIP kernel
        # The output of gemm (x) is (batch_size, out_features).
        # The bias is (out_features,). The kernel handles the broadcasting logic.
        x = self.fused_bias_add_relu_op(x, self.bias)
        
        return x