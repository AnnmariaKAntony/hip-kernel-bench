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
#include <cfloat>            // For -FLT_MAX

// Helper function for sigmoid activation: 1 / (1 + exp(-x))
__device__ inline float sigmoidf_custom(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Fused kernel for Softmax (dim=1), element-wise Subtract (channel-wise),
// Swish activation (x * sigmoid(x)), and Max reduction (dim=1).
// Each thread computes one output element (n, d, h, w).
__global__ void fused_softmax_sub_swish_channelmax_kernel(
    const float* input_ptr,          // Input tensor from MaxPool3d (N, C, D, H, W)
    const float* subtract_ptr,       // Subtract parameter (C)
    float* output_ptr,               // Output tensor (N, D, H, W)
    int N, int C, int D, int H, int W) {

    // Calculate the global index for the current output element (N, D, H, W)
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    // Total number of elements in the output tensor
    long long total_output_elements = (long long)N * D * H * W;

    if (idx < total_output_elements) {
        // Decompose the linear output index 'idx' into its N, D, H, W components
        long long temp_idx = idx;
        int w = temp_idx % W;
        temp_idx /= W;
        int h = temp_idx % H;
        temp_idx /= H;
        int d = temp_idx % D;
        temp_idx /= D;
        int n = temp_idx;

        // --- First pass for Softmax denominator (sum of exp(x)) ---
        // This loop iterates over channels for a specific (n, d, h, w) slice
        float sum_exp_val = 0.0f;
        for (int c = 0; c < C; ++c) {
            // Calculate linear input index for (n, c, d, h, w)
            long long input_linear_idx = (long long)n * C * D * H * W +
                                         (long long)c * D * H * W +
                                         (long long)d * H * W +
                                         (long long)h * W +
                                         (long long)w;
            sum_exp_val += expf(input_ptr[input_linear_idx]);
        }

        // --- Second pass for Softmax numerator, Subtract, Swish, and Channel Max ---
        float max_val_across_channels = -FLT_MAX; // Initialize with smallest possible float value

        // This loop also iterates over channels for the same (n, d, h, w) slice
        for (int c = 0; c < C; ++c) {
            // Calculate linear input index for (n, c, d, h, w)
            long long input_linear_idx = (long long)n * C * D * H * W +
                                         (long long)c * D * H * W +
                                         (long long)d * H * W +
                                         (long long)h * W +
                                         (long long)w;
            float val = input_ptr[input_linear_idx];

            // 1. Softmax (dim=1)
            // Handle potential division by zero if sum_exp_val is extremely small
            float softmax_val = (sum_exp_val == 0.0f) ? 0.0f : expf(val) / sum_exp_val;

            // 2. Subtract (channel-wise)
            float subtracted_val = softmax_val - subtract_ptr[c];

            // 3. Swish activation: x * sigmoid(x)
            float swish_val = subtracted_val * sigmoidf_custom(subtracted_val);

            // 4. Max (dim=1)
            max_val_across_channels = fmaxf(max_val_across_channels, swish_val);
        }

        // Store the final max value for the current output element
        // The output tensor has shape (N, D, H, W), so its linear index is 'idx'
        output_ptr[idx] = max_val_across_channels;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_softmax_sub_swish_channelmax_hip(torch::Tensor input, torch::Tensor subtract_param) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");

    TORCH_CHECK(subtract_param.is_cuda(), "Subtract parameter must be on GPU");
    TORCH_CHECK(subtract_param.is_floating_point(), "Subtract parameter must be a floating-point type");
    TORCH_CHECK(subtract_param.dtype() == torch::kFloat32, "Subtract parameter must be float32");
    TORCH_CHECK(subtract_param.dim() == 1, "Subtract parameter must be 1-dimensional (C)");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Ensure the subtract_param size matches the input channel dimension
    TORCH_CHECK(subtract_param.size(0) == C, "Subtract parameter size must match input channels C");

    // Create an empty output tensor on the GPU with the calculated shape and data type.
    // The fused operation reduces the channel dimension (C) to 1.
    torch::Tensor output = torch::empty({N, D, H, W}, input.options());

    // Calculate kernel launch parameters
    long long total_output_elements = (long long)N * D * H * W; // Total elements in the output tensor
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_output_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_softmax_sub_swish_channelmax_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data (output of MaxPool3d)
        subtract_param.data_ptr<float>(), // Pointer to subtract parameter
        output.data_ptr<float>(),    // Pointer to output data
        N, C, D, H, W                // Dimensions
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_softmax_sub_swish_channelmax_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_softmax_sub_swish_channelmax_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, MaxPool3d,
    followed by a fused custom HIP kernel for Softmax, Subtract, Swish, and Channel-wise Max.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        # Initialize the max pooling layer and move it to the GPU
        self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding).cuda()
        # The subtract parameter remains a PyTorch parameter, moved to GPU
        self.subtract = nn.Parameter(torch.randn(out_channels)).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_op = fused_ops.fused_softmax_sub_swish_channelmax_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation (PyTorch native)
        x = self.conv_transpose(x)
        # Perform max pooling operation (PyTorch native)
        x = self.max_pool(x)

        # Call the fused HIP kernel to replace:
        # x = torch.softmax(x, dim=1)
        # x = x - self.subtract.view(1, -1, 1, 1, 1)
        # x = torch.sigmoid(x) * x
        # x = torch.max(x, dim=1)[0]
        x = self.fused_op(x, self.subtract)
        
        return x