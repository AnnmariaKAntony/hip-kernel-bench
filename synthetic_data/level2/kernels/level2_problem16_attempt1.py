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
#include <cmath>             // For tanhf, expf, logf, fmaxf, fminf for Mish and Hardtanh

// Device function for Mish activation: x * tanh(softplus(x)) where softplus(x) = log(1 + exp(x))
__device__ float mish_activation(float x) {
    // softplus(x) = log(1 + exp(x))
    float softplus_x = logf(1.0f + expf(x));
    // Mish(x) = x * tanhf(softplus(x))
    return x * tanhf(softplus_x);
}

// Fused kernel for Mish activation, scalar addition, Hardtanh activation, and scalar scaling
// This kernel takes an NCHW tensor, applies Mish, adds a scalar, applies Hardtanh,
// and then scales the result by a scalar, all element-wise.
__global__ void fused_mish_add_hardtanh_scale_kernel(
    const float* input,
    float* output,
    int total_elements,
    float add_value,
    float scale,
    float hardtanh_min,
    float hardtanh_max
) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];

        // 1. Mish activation
        val = mish_activation(val);

        // 2. Add scalar value
        val = val + add_value;

        // 3. Hardtanh activation: max(min_val, min(max_val, x))
        val = fmaxf(hardtanh_min, fminf(hardtanh_max, val));

        // 4. Scalar scaling
        val = val * scale;

        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_mish_add_hardtanh_scale_hip(
    torch::Tensor input,
    float add_value,
    float scale,
    float hardtanh_min,
    float hardtanh_max
) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4-dimensional (N, C, H, W)");

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    int total_elements = input.numel();
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_mish_add_hardtanh_scale_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        total_elements,              // Total number of elements to process
        add_value,                   // Scalar value to add
        scale,                       // Scalar value to multiply
        hardtanh_min,                // Hardtanh min value
        hardtanh_max                 // Hardtanh max value
    );

    // Optional: Synchronize to catch potential errors from kernel launch (for debugging)
    // hipError_t err = hipGetLastError();
    // TORCH_CHECK(err == hipSuccess, "HIP error: %s", hipGetErrorString(err));

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_mish_add_hardtanh_scale_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_mish_add_hardtanh_scale_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a transposed convolution, then a fused
    Mish activation, scalar addition, Hardtanh activation, and scalar scaling
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding).cuda()
        
        # Store scalar parameters to pass to the fused kernel
        self.add_value = add_value
        self.scale = scale
        self.hardtanh_min = -1.0 # Hardcoded as per original model
        self.hardtanh_max = 1.0  # Hardcoded as per original model

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        # In a typical PyTorch workflow, the input x would already be on the correct device.
        # Adding .cuda() here ensures it for standalone testing, but might be redundant
        # if the input is already handled by a DataLoader or prior operations on GPU.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for Mish, Add, Hardtanh, and Scale operations
        return fused_ops.fused_mish_add_hardtanh_scale_hip(
            x,
            self.add_value,
            self.scale,
            self.hardtanh_min,
            self.hardtanh_max
        )