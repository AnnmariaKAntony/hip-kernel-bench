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

// Fused kernel for Softmax (over channels), Bias Add, Scaling, and Sigmoid (element-wise)
// Input tensor is 4D: (N, C, H, W)
// Softmax is applied along dimension 1 (channels C)
// Bias is (C, 1, 1) and broadcasted
// Scaling is by a scalar factor
__global__ void fused_softmax_bias_scale_sigmoid_kernel(const float* input_ptr, const float* bias_ptr, float* output_ptr,
                                                        int N, int C, int H, int W, float scaling_factor) {
    // Each thread processes one (N, H, W) spatial slice for all channels C.
    long long total_spatial_elements = (long long)N * H * W;
    long long idx_spatial = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx_spatial < total_spatial_elements) {
        // Deconstruct idx_spatial into (n, h, w) coordinates
        long long current_idx_spatial = idx_spatial;
        int n = current_idx_spatial / ((long long)H * W);
        current_idx_spatial %= ((long long)H * W);
        int h = current_idx_spatial / W;
        int w = current_idx_spatial % W;

        // --- Softmax Calculation ---
        // Step 1: Find the maximum value across channels for numerical stability
        float max_val = -FLT_MAX; 

        for (int c = 0; c < C; ++c) {
            long long input_linear_idx = n * ((long long)C * H * W) +
                                         c * ((long long)H * W) +
                                         h * W + w;
            max_val = fmaxf(max_val, input_ptr[input_linear_idx]);
        }

        // Step 2: Compute the sum of exponentials (denominator for softmax)
        float sum_exp = 0.0f;
        for (int c = 0; c < C; ++c) {
            long long input_linear_idx = n * ((long long)C * H * W) +
                                         c * ((long long)H * W) +
                                         h * W + w;
            sum_exp += expf(input_ptr[input_linear_idx] - max_val);
        }

        // Step 3: Compute Softmax and then apply Bias, Scaling, and Sigmoid for each channel
        for (int c = 0; c < C; ++c) {
            long long input_output_linear_idx = n * ((long long)C * H * W) +
                                                c * ((long long)H * W) +
                                                h * W + w;
            
            // Softmax calculation
            float softmax_val = expf(input_ptr[input_output_linear_idx] - max_val) / sum_exp;
            
            // Apply Bias Add: x = x_softmax + bias[c]
            float val_after_bias = softmax_val + bias_ptr[c]; // bias_ptr[c] effectively handles (C, 1, 1) broadcast
            
            // Apply Scaling: x = x * scaling_factor
            float val_after_scale = val_after_bias * scaling_factor;
            
            // Apply Sigmoid: x = 1.0f / (1.0f + expf(-x))
            output_ptr[input_output_linear_idx] = 1.0f / (1.0f + expf(-val_after_scale));
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_softmax_bias_scale_sigmoid_hip(torch::Tensor input_tensor, torch::Tensor bias_tensor, float scaling_factor) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input_tensor.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(bias_tensor.is_cuda(), "Bias tensor must be on GPU");
    TORCH_CHECK(input_tensor.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(bias_tensor.is_floating_point(), "Bias tensor must be a floating-point type");
    TORCH_CHECK(input_tensor.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(bias_tensor.dtype() == torch::kFloat32, "Bias tensor must be float32");

    // Ensure input tensor is 4D (N, C, H, W)
    TORCH_CHECK(input_tensor.dim() == 4, "Input tensor must be 4-dimensional (N, C, H, W)");
    
    // Ensure bias tensor is 3D (C, 1, 1) and its channel dimension matches input's channel dimension
    TORCH_CHECK(bias_tensor.dim() == 3, "Bias tensor must be 3-dimensional (C, 1, 1)");
    TORCH_CHECK(bias_tensor.size(0) == input_tensor.size(1), "Bias channels must match input channels");
    TORCH_CHECK(bias_tensor.size(1) == 1 && bias_tensor.size(2) == 1, "Bias spatial dimensions must be 1x1 for broadcasting");
    
    // Get dimensions of the input tensor
    int N = input_tensor.size(0);
    int C = input_tensor.size(1);
    int H = input_tensor.size(2);
    int W = input_tensor.size(3);

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input_tensor);

    // Calculate kernel launch parameters
    // Each thread processes one (N, H, W) spatial location.
    long long total_spatial_elements = (long long)N * H * W; 
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_spatial_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_softmax_bias_scale_sigmoid_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input_tensor.data_ptr<float>(), // Pointer to input data (output of conv_transpose)
                       bias_tensor.data_ptr<float>(),  // Pointer to bias data
                       output.data_ptr<float>(),       // Pointer to output data
                       N, C, H, W,                     // Dimensions passed to the kernel
                       scaling_factor                  // Scalar scaling factor
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_softmax_bias_scale_sigmoid_ops = load_inline(
    name="fused_softmax_bias_scale_sigmoid_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_softmax_bias_scale_sigmoid_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a transposed convolution, then a fused
    Softmax (over channels), Bias Add, Scaling, and Sigmoid (element-wise)
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda() 
        self.scaling_factor = scaling_factor
        
        # Store a reference to the fused HIP operation
        self.fused_op = fused_softmax_bias_scale_sigmoid_ops.fused_softmax_bias_scale_sigmoid_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for Softmax, Bias Add, Scaling, and Sigmoid
        return self.fused_op(x, self.bias, self.scaling_factor)