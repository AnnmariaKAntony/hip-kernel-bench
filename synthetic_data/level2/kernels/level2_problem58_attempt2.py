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
#include <cmath>             // For expf, logf, fmaxf, fminf
#include <cfloat>            // For FLT_MAX

// Fused kernel for LogSumExp (dim=1, keepdim=True), HardSwish, subtraction, and clamp.
// This kernel processes elements of a 5D tensor (N, C, D, H, W).
// Each thread computes the entire reduction and subsequent element-wise operations
// for one (N, D, H, W) spatial location.
__global__ void fused_logsumexp_hardswish_sub_clamp_kernel(const float* conv_out_ptr, float bias_val, float* output_ptr,
                                                         int N, int C_in, int D, int H, int W) {
    // Total number of output spatial elements (N * D * H * W)
    // The output tensor will have shape (N, 1, D, H, W)
    long long total_output_spatial_elements = (long long)N * D * H * W;
    // Calculate the global index for the current thread
    long long idx_output_flat = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx_output_flat < total_output_spatial_elements) {
        // Map idx_output_flat to (n, d, h, w) for the logical output tensor
        long long w_out = idx_output_flat % W;
        long long h_out = (idx_output_flat / W) % H;
        long long d_out = (idx_output_flat / ((long long)H * W)) % D;
        long long n_out = idx_output_flat / ((long long)D * H * W);

        // --- 1. LogSumExp calculation along the channel dimension (C_in) ---
        // Numerically stable logsumexp: log(sum(exp(x_i))) = log(sum(exp(x_i - max_x))) + max_x

        // First pass: Find max_val for numerical stability
        float max_val = -FLT_MAX; // Initialize with negative infinity
        for (int c_idx = 0; c_idx < C_in; ++c_idx) {
            long long input_idx = n_out * ((long long)C_in * D * H * W) +
                                  c_idx * ((long long)D * H * W) +
                                  d_out * ((long long)H * W) +
                                  h_out * W + w_out;
            if (conv_out_ptr[input_idx] > max_val) {
                max_val = conv_out_ptr[input_idx];
            }
        }

        // Second pass: Compute sum of exponentials
        float sum_exp = 0.0f;
        for (int c_idx = 0; c_idx < C_in; ++c_idx) {
            long long input_idx = n_out * ((long long)C_in * D * H * W) +
                                  c_idx * ((long long)D * H * W) +
                                  d_out * ((long long)H * W) +
                                  h_out * W + w_out;
            sum_exp += expf(conv_out_ptr[input_idx] - max_val);
        }

        float logsumexp_val = logf(sum_exp) + max_val;

        // --- 2. HardSwish: x * sigmoid(x + 3) / 6 ---
        // Where x is the result of logsumexp_val
        float hardswish_arg_for_sigmoid = logsumexp_val + 3.0f;
        float sigmoid_val = 1.0f / (1.0f + expf(-hardswish_arg_for_sigmoid));
        float hardswish_result = logsumexp_val * sigmoid_val / 6.0f;

        // --- 3. Subtraction: x - self.bias ---
        // Where x is the result of hardswish_result
        float subtracted_result = hardswish_result - bias_val;

        // --- 4. Clamp: clamp(x, min=-1, max=1) ---
        // Where x is the result of subtracted_result
        float clamped_result = fmaxf(-1.0f, fminf(1.0f, subtracted_result));

        // Store result in output tensor (N, 1, D, H, W)
        // The channel dimension for output is 0 as keepdim=True
        long long output_idx = n_out * ((long long)1 * D * H * W) +
                               0 * ((long long)D * H * W) + // channel index is always 0
                               d_out * ((long long)H * W) +
                               h_out * W + w_out;

        output_ptr[output_idx] = clamped_result;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_post_conv_transpose_hip(torch::Tensor conv_out, torch::Tensor bias) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(conv_out.is_cuda(), "Input tensor 'conv_out' must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on GPU");
    TORCH_CHECK(conv_out.is_floating_point(), "Input tensor 'conv_out' must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias tensor must be a floating-point type");
    TORCH_CHECK(conv_out.dtype() == torch::kFloat32, "Input tensor 'conv_out' must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias tensor must be float32");

    // Ensure input tensor is 5D (N, C, D, H, W)
    TORCH_CHECK(conv_out.dim() == 5, "Input tensor 'conv_out' must be 5-dimensional (N, C, D, H, W)");
    // Ensure bias tensor is 4D (1, 1, 1, 1) and contains exactly one element
    TORCH_CHECK(bias.dim() == 4, "Bias tensor must be 4-dimensional (1, 1, 1, 1)");
    TORCH_CHECK(bias.numel() == 1, "Bias tensor must contain exactly one element for scalar subtraction");

    // Get dimensions of the input tensor from conv_transpose
    int N = conv_out.size(0);
    int C_in = conv_out.size(1); // Output channels from conv_transpose, used for LogSumExp reduction
    int D = conv_out.size(2);
    int H = conv_out.size(3);
    int W = conv_out.size(4);

    // Extract the scalar bias value from the tensor
    float bias_val = bias.item<float>();

    // Create an empty output tensor on the GPU with shape (N, 1, D, H, W)
    torch::Tensor output = torch::empty({N, 1, D, H, W}, conv_out.options());

    // Calculate kernel launch parameters
    long long total_output_spatial_elements = (long long)N * D * H * W;
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_output_spatial_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_logsumexp_hardswish_sub_clamp_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(),     // Pointer to conv_transpose output data
        bias_val,                       // Scalar bias value
        output.data_ptr<float>(),       // Pointer to output data
        N, C_in, D, H, W                // Dimensions passed to the kernel
    );

    // Optional: Synchronize to catch potential errors from kernel launch (for debugging)
    // hipError_t err = hipGetLastError();
    // TORCH_CHECK(err == hipSuccess, "HIP error: %s", hipGetErrorString(err));

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_post_conv_transpose_ops = load_inline(
    name="fused_post_conv_transpose_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_post_conv_transpose_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, then fuses
    LogSumExp, HardSwish, scalar subtraction, and clamp operations into a
    custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        # Initialize the bias parameter and move it to the GPU
        # Ensure bias_shape is (1, 1, 1, 1) as expected by the original model and kernel
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_op = fused_post_conv_transpose_ops.fused_post_conv_transpose_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for the remaining operations:
        # 1. x = torch.logsumexp(x, dim=1, keepdim=True)
        # 2. x = x * torch.sigmoid(x + 3) / 6 (HardSwish)
        # 3. x = x - self.bias (scalar subtraction)
        # 4. x = torch.clamp(x, min=-1, max=1)
        return self.fused_op(x, self.bias)