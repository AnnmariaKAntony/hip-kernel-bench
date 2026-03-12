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
#include <cmath>             // For erff, fminf
#include <float.h>           // For FLT_MAX

// Fused kernel for:
// 1. torch.min(x, dim=1, keepdim=True)[0] (minimum along channel dimension)
// 2. torch.sum(x, dim=2, keepdim=True) (sum along height dimension)
// 3. torch.nn.functional.gelu(x) (using erf approximation)
// 4. x = x + self.bias (element-wise addition with a scalar bias)
//
// Input `conv_out_ptr` is the output of ConvTranspose2d with shape (B, C, H, W).
// The kernel computes the final output of shape (B, 1, 1, W).
// Each thread processes one (batch_idx, width_idx) element of the final output.
__global__ void fused_min_sum_gelu_bias_kernel(const float* conv_out_ptr, const float* bias_ptr, float* output_ptr,
                                                 int B, int C, int H, int W) {
    // Calculate the global index for the current thread
    // Each thread corresponds to an element in the final (B, 1, 1, W) output tensor.
    // The total number of such elements is B * W.
    int total_output_elements = B * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_output_elements) {
        int b = idx / W; // Batch index for the current output element
        int w = idx % W; // Width index for the current output element

        float current_sum_h = 0.0f; // Accumulator for the sum along height (H)

        // Loop through the height dimension (H)
        for (int h = 0; h < H; ++h) {
            float current_min_c = FLT_MAX; // Initialize with max float value for min reduction along channel (C)

            // Loop through the channel dimension (C) to find the minimum
            for (int c = 0; c < C; ++c) {
                // Calculate the linear index for conv_out_ptr (B, C, H, W)
                // index = b * (C*H*W) + c * (H*W) + h * W + w
                float val = conv_out_ptr[b * C * H * W + c * H * W + h * W + w];
                current_min_c = fminf(current_min_c, val);
            }
            // Add the minimum found for this (b, h, w) slice to the sum
            current_sum_h += current_min_c;
        }

        // Apply GELU activation using the approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
        // The previous error was due to redefinition of M_SQRT1_2 which is already in math.h.
        // We define our own float constant with a unique name to avoid conflicts and ensure float precision.
        const float INV_SQRT2_F = 0.70710678118f; 
        float gelu_val = 0.5f * current_sum_h * (1.0f + erff(current_sum_h * INV_SQRT2_F));

        // Add bias. The bias tensor is (1, 1, 1), so it's a single scalar value.
        // It's broadcasted across all output elements.
        float final_output = gelu_val + bias_ptr[0];

        // Store the final computed value into the output tensor (B, 1, 1, W)
        // The linear index for output_ptr is b * W + w (since the middle two dimensions are 1)
        output_ptr[b * W + w] = final_output;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_min_sum_gelu_bias_hip(torch::Tensor conv_out, torch::Tensor bias) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(conv_out.is_cuda(), "Input tensor 'conv_out' must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on GPU");
    TORCH_CHECK(conv_out.is_floating_point(), "Input tensor 'conv_out' must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias tensor must be a floating-point type");
    TORCH_CHECK(conv_out.dtype() == torch::kFloat32, "Input tensor 'conv_out' must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias tensor must be float32");

    // Ensure input tensor 'conv_out' is 4D (B, C, H, W)
    TORCH_CHECK(conv_out.dim() == 4, "Input tensor 'conv_out' must be 4-dimensional (B, C, H, W)");
    // Ensure bias tensor is 3D (1, 1, 1)
    TORCH_CHECK(bias.dim() == 3, "Bias tensor must be 3-dimensional (1, 1, 1)");
    TORCH_CHECK(bias.size(0) == 1 && bias.size(1) == 1 && bias.size(2) == 1, "Bias tensor must be (1, 1, 1)");

    // Get dimensions of the input tensor from ConvTranspose2d
    int B = conv_out.size(0);
    int C = conv_out.size(1);
    int H = conv_out.size(2);
    int W = conv_out.size(3);

    // Create an empty output tensor on the GPU with the calculated shape (B, 1, 1, W)
    // The options (dtype, device) are inherited from conv_out
    torch::Tensor output = torch::empty({B, 1, 1, W}, conv_out.options());

    // Calculate kernel launch parameters
    int total_output_elements = B * W; // Number of elements in the final output tensor
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_output_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_min_sum_gelu_bias_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(),     // Pointer to the ConvTranspose2d output data
        bias.data_ptr<float>(),         // Pointer to the bias data
        output.data_ptr<float>(),       // Pointer to the output data
        B, C, H, W                      // Dimensions of the ConvTranspose2d output
    );

    // Optional: Synchronize to catch potential errors from kernel launch (for debugging)
    // hipError_t err = hipGetLastError();
    // TORCH_CHECK(err == hipSuccess, "HIP error: %s", hipGetErrorString(err));

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops_extension = load_inline(
    name="fused_min_sum_gelu_bias_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_min_sum_gelu_bias_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a transposed convolution, then a fused
    minimum, sum, GELU activation, and bias addition using a custom HIP kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_kernel_op = fused_ops_extension.fused_min_sum_gelu_bias_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x_conv = self.conv_transpose(x)

        # Call the fused HIP kernel for the remaining operations:
        # x = torch.min(x_conv, dim=1, keepdim=True)[0]
        # x = torch.sum(x, dim=2, keepdim=True)
        # x = torch.nn.functional.gelu(x)
        # x = x + self.bias
        return self.fused_kernel_op(x_conv, self.bias)

# The following part is for testing and demonstration, similar to the original problem context.
if __name__ == '__main__':
    batch_size = 16
    in_channels = 64
    out_channels = 128
    height, width = 128, 128
    kernel_size = 3
    stride = 2
    padding = 1
    output_padding = 1
    bias_shape = (1, 1, 1)

    def get_inputs():
        return [torch.rand(batch_size, in_channels, height, width)]

    def get_init_inputs():
        return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]

    # Instantiate the original model for comparison
    model_orig = Model(*get_init_inputs()).cuda()
    # Instantiate the optimized model
    model_new = ModelNew(*get_init_inputs())

    # Ensure weights are the same for comparison (optional, but good for testing)
    model_new.conv_transpose.weight = model_orig.conv_transpose.weight
    model_new.conv_transpose.bias = model_orig.conv_transpose.bias
    model_new.bias = model_orig.bias

    # Get input data
    input_data = get_inputs()[0].cuda()

    # Run original model
    output_orig = model_orig(input_data)
    print("Original model output shape:", output_orig.shape)

    # Run optimized model
    output_new = model_new(input_data)
    print("Optimized model output shape:", output_new.shape)

    # Compare outputs
    tolerance = 1e-4
    if torch.allclose(output_orig, output_new, atol=tolerance, rtol=tolerance):
        print("Outputs match within tolerance!")
    else:
        print("Outputs DO NOT match!")
        max_diff = torch.max(torch.abs(output_orig - output_new))
        print(f"Max absolute difference: {max_diff}")
        print("Original output sample:", output_orig.flatten()[:5])
        print("New output sample:", output_new.flatten()[:5])