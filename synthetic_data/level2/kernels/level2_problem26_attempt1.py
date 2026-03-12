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
#include <cmath>             // For fmaxf, fminf (used in HardSwish)

// Fused kernel for element-wise addition and HardSwish activation
// This kernel takes the output of a transposed convolution (conv_out) and an
// additional input tensor (add_input), performs:
// 1. y = conv_out + add_input
// 2. result = y * HardSwish(y)
// where HardSwish(y) = y * min(max(y + 3, 0), 6) / 6
// The overall operation simplifies to: result = y * (y * min(max(y + 3, 0), 6) / 6)
__global__ void fused_add_hardswish_kernel(const float* conv_out_ptr, const float* add_input_ptr, float* output_ptr,
                                           long long total_elements) {
    // Calculate the global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float conv_out_val = conv_out_ptr[idx];
        float add_input_val = add_input_ptr[idx];

        // Step 1: y = conv_out + add_input
        float y = conv_out_val + add_input_val;

        // Step 2: Calculate HardSwish(y)
        // HardSwish(y) = y * min(max(y + 3, 0), 6) / 6
        float y_plus_3 = y + 3.0f;
        // Equivalent to torch.clamp(y_plus_3, 0, 6)
        float relu6_val = fmaxf(0.0f, fminf(6.0f, y_plus_3)); 

        float hardswish_y = y * relu6_val / 6.0f;

        // Step 3: Final output = y * HardSwish(y)
        output_ptr[idx] = y * hardswish_y;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_add_hardswish_hip(torch::Tensor conv_out, torch::Tensor add_input) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(conv_out.is_cuda(), "Input tensor 'conv_out' must be on GPU");
    TORCH_CHECK(add_input.is_cuda(), "Input tensor 'add_input' must be on GPU");
    TORCH_CHECK(conv_out.is_floating_point(), "Input tensor 'conv_out' must be a floating-point type");
    TORCH_CHECK(add_input.is_floating_point(), "Input tensor 'add_input' must be a floating-point type");
    TORCH_CHECK(conv_out.dtype() == torch::kFloat32, "Input tensor 'conv_out' must be float32");
    TORCH_CHECK(add_input.dtype() == torch::kFloat32, "Input tensor 'add_input' must be float32");

    // Ensure dimensions match for element-wise operations
    TORCH_CHECK(conv_out.sizes() == add_input.sizes(), "Input tensors must have the same shape for element-wise operations");
    TORCH_CHECK(conv_out.dim() == 5, "Input tensor 'conv_out' must be 5-dimensional (N, C, D, H, W)");

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(conv_out);

    // Calculate kernel launch parameters
    long long total_elements = conv_out.numel();
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_add_hardswish_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(),     // Pointer to conv_transpose output data
        add_input.data_ptr<float>(),    // Pointer to add_input data
        output.data_ptr<float>(),       // Pointer to output data
        total_elements                  // Total number of elements
    );

    // Optional: Synchronize to catch potential errors from kernel launch (for debugging)
    // hipError_t err = hipGetLastError();
    // TORCH_CHECK(err == hipSuccess, "HIP error: %s", hipGetErrorString(err));

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_add_hardswish_ops = load_inline(
    name="fused_add_hardswish_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_add_hardswish_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, then a fused
    element-wise addition and HardSwish activation using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        # The original model defined a self.bias parameter but did not use it in its forward pass.
        # nn.ConvTranspose3d typically includes its own bias by default.
        # We will not include the unused self.bias parameter in the optimized model.
        # self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()

        # Store a reference to the fused HIP operation
        self.fused_op = fused_add_hardswish_ops.fused_add_hardswish_hip

    def forward(self, x, add_input):
        # Ensure the input tensors are on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()
        if not add_input.is_cuda:
            add_input = add_input.cuda()

        # Perform the transposed convolution operation
        x_conv_out = self.conv_transpose(x)

        # Call the fused HIP kernel for the remaining operations:
        # 1. y = x_conv_out + add_input
        # 2. result = y * HardSwish(y)
        return self.fused_op(x_conv_out, add_input)