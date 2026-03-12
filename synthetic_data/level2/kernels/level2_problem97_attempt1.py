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

// Fused kernel for element-wise bias addition, division by a scalar, and Swish activation.
// This kernel operates element-wise on the input tensor.
__global__ void fused_post_bn_ops_kernel(
    const float* input,
    float* output,
    float bias_scalar,
    float divide_value,
    int total_elements) {

    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // 1. Element-wise bias addition (scalar broadcast)
        val = val + bias_scalar;

        // 2. Element-wise division by a scalar
        // TORCH_CHECK handles division by zero at a higher level if divide_value is 0.
        // If divide_value could be 0, more robust handling might be needed here (e.g., check and return inf/nan).
        // Assuming divide_value is non-zero based on typical usage.
        val = val / divide_value;

        // 3. Swish activation: x * sigmoid(x)
        // sigmoid(x) = 1 / (1 + exp(-x))
        float sigmoid_val = 1.0f / (1.0f + expf(-val));
        val = val * sigmoid_val;
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_post_bn_ops_hip(
    torch::Tensor input,
    torch::Tensor bias_tensor,
    float divide_value) {

    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(bias_tensor.is_cuda(), "Bias tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(bias_tensor.is_floating_point(), "Bias tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(bias_tensor.dtype() == torch::kFloat32, "Bias tensor must be float32");
    TORCH_CHECK(bias_tensor.numel() == 1, "Bias tensor must contain exactly one element for scalar broadcast.");
    TORCH_CHECK(divide_value != 0.0f, "Division by zero is not allowed for 'divide_value'.");

    // Get the total number of elements in the input tensor
    int total_elements = input.numel();
    
    // Extract the scalar bias value from the 1-element bias tensor
    float bias_scalar = bias_tensor.item<float>();

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_post_bn_ops_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       output.data_ptr<float>(),    // Pointer to output data
                       bias_scalar,                 // Scalar bias value
                       divide_value,                // Scalar division value
                       total_elements               // Total number of elements to process
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_post_bn_ops_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_post_bn_ops_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication, batch normalization,
    and then a fused bias addition, division, and Swish activation using a custom HIP kernel.
    """
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,), divide_value=1.0):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.matmul = nn.Linear(in_features, out_features).cuda()
        # Initialize BatchNorm1d and move it to the GPU
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        self.divide_value = divide_value
        # Store a reference to the fused HIP kernel function
        self.fused_post_bn_ops = fused_ops.fused_post_bn_ops_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the matrix multiplication
        # Output shape: (batch_size, out_features)
        x = self.matmul(x)

        # 2. Perform Batch Normalization
        x = self.bn(x)
        
        # 3. Call the fused HIP kernel for element-wise bias addition, division, and Swish activation
        # This replaces:
        # x = x + self.bias
        # x = x / self.divide_value
        # x = x * torch.sigmoid(x)
        x = self.fused_post_bn_ops(x, self.bias, self.divide_value)
        
        return x