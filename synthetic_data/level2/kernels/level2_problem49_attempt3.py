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
#include <cmath>             // For expf, fmaxf
#include <cfloat>            // For FLT_MAX

// Fused kernel for Softmax (over channels) followed by Sigmoid (element-wise)
// Input tensor is 5D: (N, C, D, H, W)
// Softmax is applied along dimension 1 (channels C)
__global__ void fused_softmax_sigmoid_kernel(const float* input_ptr, float* output_ptr,
                                           int N, int C, int D, int H, int W) {
    // Each thread processes one (D, H, W) spatial slice for one batch element N.
    // This means each thread computes the softmax and sigmoid for all channels C
    // at a specific (n, d, h, w) location.
    long long total_spatial_elements = (long long)N * D * H * W;
    long long idx_spatial = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx_spatial < total_spatial_elements) {
        // Deconstruct idx_spatial into (n, d, h, w) coordinates
        long long current_idx_spatial = idx_spatial;
        int n = current_idx_spatial / ((long long)D * H * W);
        current_idx_spatial %= ((long long)D * H * W);
        int d = current_idx_spatial / ((long long)H * W);
        current_idx_spatial %= ((long long)H * W);
        int h = current_idx_spatial / W;
        int w = current_idx_spatial % W;

        // --- Softmax Calculation ---
        // Step 1: Find the maximum value across channels for numerical stability
        float max_val = -FLT_MAX; 

        for (int c = 0; c < C; ++c) {
            long long input_linear_idx = n * ((long long)C * D * H * W) +
                                         c * ((long long)D * H * W) +
                                         d * ((long long)H * W) +
                                         h * W + w;
            max_val = fmaxf(max_val, input_ptr[input_linear_idx]);
        }

        // Step 2: Compute the sum of exponentials (denominator for softmax)
        float sum_exp = 0.0f;
        for (int c = 0; c < C; ++c) {
            long long input_linear_idx = n * ((long long)C * D * H * W) +
                                         c * ((long long)D * H * W) +
                                         d * ((long long)H * W) +
                                         h * W + w;
            sum_exp += expf(input_ptr[input_linear_idx] - max_val);
        }

        // Step 3: Compute Softmax and then Sigmoid for each channel
        for (int c = 0; c < C; ++c) {
            long long input_output_linear_idx = n * ((long long)C * D * H * W) +
                                                c * ((long long)D * H * W) +
                                                d * ((long long)H * W) +
                                                h * W + w;
            // Softmax calculation
            float softmax_val = expf(input_ptr[input_output_linear_idx] - max_val) / sum_exp;
            
            // Step 4: Apply Sigmoid to the softmax output
            output_ptr[input_output_linear_idx] = 1.0f / (1.0f + expf(-softmax_val));
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_softmax_sigmoid_hip(torch::Tensor input_tensor) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input_tensor.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input_tensor.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input_tensor.dtype() == torch::kFloat32, "Input tensor must be float32");

    // Ensure input tensor is 5D (N, C, D, H, W)
    TORCH_CHECK(input_tensor.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");
    
    // Get dimensions of the input tensor
    int N = input_tensor.size(0);
    int C = input_tensor.size(1);
    int D = input_tensor.size(2);
    int H = input_tensor.size(3);
    int W = input_tensor.size(4);

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input_tensor);

    // Calculate kernel launch parameters
    // Each thread processes one (D, H, W) slice across all channels.
    long long total_spatial_elements = (long long)N * D * H * W; 
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_spatial_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_softmax_sigmoid_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input_tensor.data_ptr<float>(), // Pointer to input data
                       output.data_ptr<float>(),       // Pointer to output data
                       N, C, D, H, W                   // Dimensions passed to the kernel
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_softmax_sigmoid_ops = load_inline(
    name="fused_softmax_sigmoid_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_softmax_sigmoid_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, then a fused
    Softmax (over channels) and Sigmoid (element-wise) activation using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_op = fused_softmax_sigmoid_ops.fused_softmax_sigmoid_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        # In a typical PyTorch workflow, the input x would already be on the correct device.
        # Adding .cuda() here ensures it for standalone testing, but might be redundant
        # if the input is already handled by a DataLoader or prior operations on GPU.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for Softmax and Sigmoid
        return self.fused_op(x)