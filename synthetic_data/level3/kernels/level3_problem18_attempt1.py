import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

fused_expand_concat_relu_cpp_source = """
// CRITICAL RULE 2: Include hip/hip_runtime.h for HIP API
#include <hip/hip_runtime.h>
#include <cstdio> // For fprintf and stderr for hipGetLastError
#include <torch/extension.h> // Required for torch::Tensor operations in the C++ wrapper

// Kernel for fusing ReLU activation on two branches and then concatenating them along the channel dimension.
// Assumes NCHW format for all input and output tensors.
__global__ void fused_expand_concat_relu_kernel(
    const float* expand1x1_out_ptr, int C1,
    const float* expand3x3_out_ptr, int C2,
    float* out_ptr,
    int B, int H, int W, int total_C) {

    // Calculate global flattened index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total elements in the output tensor
    int total_elements_out = B * total_C * H * W;

    if (idx < total_elements_out) {
        // Decompose flattened index to B, C, H, W coordinates for the OUTPUT
        // These calculations assume row-major (C-style) indexing for a flattened tensor
        int w_out = idx % W;
        int h_out = (idx / W) % H;
        int c_out = (idx / (W * H)) % total_C;
        int b_out = idx / (total_C * H * W);

        // Stride for H*W for NCHW format
        int spatial_stride = H * W;

        float value;
        // Determine which branch this output channel belongs to and get the value
        if (c_out < C1) {
            // Belongs to expand1x1 branch
            int c_in = c_out;
            // Calculate index in the source tensor (b_out, c_in, h_out, w_out)
            int input_idx = b_out * C1 * spatial_stride + c_in * spatial_stride + h_out * W + w_out;
            value = expand1x1_out_ptr[input_idx];
        } else { // c_out >= C1
            // Belongs to expand3x3 branch
            int c_in = c_out - C1;
            int input_idx = b_out * C2 * spatial_stride + c_in * spatial_stride + h_out * W + w_out;
            value = expand3x3_out_ptr[input_idx];
        }
        
        // Apply ReLU activation
        out_ptr[idx] = (value > 0.0f) ? value : 0.0f;
    }
}

// C++ wrapper function to launch the HIP kernel
torch::Tensor fused_expand_concat_relu_hip(
    torch::Tensor expand1x1_out,
    torch::Tensor expand3x3_out) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    expand1x1_out = expand1x1_out.contiguous();
    expand3x3_out = expand3x3_out.contiguous();

    // Get dimensions from the input tensors
    // All branches must have the same B, H, W
    int B = expand1x1_out.size(0);
    int C1 = expand1x1_out.size(1);
    int H = expand1x1_out.size(2);
    int W = expand1x1_out.size(3);

    int C2 = expand3x3_out.size(1);
    // Sanity check (optional but good practice): expand3x3_out should have same B, H, W
    if (B != expand3x3_out.size(0) || H != expand3x3_out.size(2) || W != expand3x3_out.size(3)) {
        AT_ERROR("Mismatched dimensions for expand3x3_out tensor!");
    }

    int total_C = C1 + C2;

    // Create the output tensor on the same device and with the same data type as input 'expand1x1_out'
    auto out = torch::zeros({B, total_C, H, W}, expand1x1_out.options());

    // Define block and grid dimensions for kernel launch
    int total_elements = B * total_C * H * W;
    const int block_size = 256; // A common block size, adjust for optimal performance
    // Calculate grid dimensions to cover all elements
    int num_blocks = (total_elements + block_size - 1) / block_size;

    // CRITICAL RULE 3: Use the <<<blocks, threads>>> launch syntax
    fused_expand_concat_relu_kernel<<<num_blocks, block_size>>>(
        expand1x1_out.data_ptr<float>(), C1,
        expand3x3_out.data_ptr<float>(), C2,
        out.data_ptr<float>(),
        B, H, W, total_C
    );

    // Check for any HIP errors after kernel launch
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "HIP error in fused_expand_concat_relu_hip: %s\\n", hipGetErrorString(err));
        // A more robust error handling for PyTorch extensions would be AT_HIP_CHECK(hipGetLastError());
        // which throws a C++ exception that PyTorch can catch and convert to a Python RuntimeError.
        AT_ERROR("HIP kernel launch failed: %s", hipGetErrorString(err));
    }

    return out;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources (as a string)
fused_expand_concat_relu = load_inline(
    name="fused_expand_concat_relu_extension",
    cpp_sources=fused_expand_concat_relu_cpp_source,
    functions=["fused_expand_concat_relu_hip"],
    verbose=False, # Set to True for detailed compilation output, False for cleaner output
)

class FireModuleNew(nn.Module):
    def __init__(self, in_channels, squeeze_channels, expand1x1_channels, expand3x3_channels):
        """
        :param in_channels: Number of input channels
        :param squeeze_channels: Number of output channels for the squeeze layer
        :param expand1x1_channels: Number of output channels for the 1x1 expand layer
        :param expand3x3_channels: Number of output channels for the 3x3 expand layer
        """
        super(FireModuleNew, self).__init__()
        
        self.squeeze = nn.Conv2d(in_channels, squeeze_channels, kernel_size=1)
        # The first activation is not fused, it remains native PyTorch
        self.squeeze_activation = nn.ReLU(inplace=True)
        
        self.expand1x1 = nn.Conv2d(squeeze_channels, expand1x1_channels, kernel_size=1)
        # The ReLU for expand1x1 and concatenation are now fused into the custom kernel
        
        self.expand3x3 = nn.Conv2d(squeeze_channels, expand3x3_channels, kernel_size=3, padding=1)
        # The ReLU for expand3x3 and concatenation are now fused into the custom kernel

        # Store the custom fused operation loaded from the HIP source
        self.fused_op = fused_expand_concat_relu
    
    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, in_channels, height, width)
        :return: Output tensor, shape (batch_size, expand1x1_channels + expand3x3_channels, height, width)
        """
        # First squeeze layer and its activation remain native PyTorch
        squeezed_x = self.squeeze_activation(self.squeeze(x))

        # Apply the expand convolutions. Their outputs are directly passed to the fused kernel.
        expand1x1_output = self.expand1x1(squeezed_x)
        expand3x3_output = self.expand3x3(squeezed_x)

        # Use the custom HIP kernel to fuse ReLU activations and concatenation
        return self.fused_op.fused_expand_concat_relu_hip(expand1x1_output, expand3x3_output)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        """
        :param num_classes: Number of output classes
        """
        super(ModelNew, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=7, stride=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            FireModuleNew(96, 16, 64, 64),
            FireModuleNew(128, 16, 64, 64),
            FireModuleNew(128, 32, 128, 128),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            FireModuleNew(256, 32, 128, 128),
            FireModuleNew(256, 48, 192, 192),
            FireModuleNew(384, 48, 192, 192),
            FireModuleNew(384, 64, 256, 256),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            FireModuleNew(512, 64, 256, 256),
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.0),
            nn.Conv2d(512, num_classes, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
    
    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, 3, height, width)
        :return: Output tensor, shape (batch_size, num_classes)
        """
        x = self.features(x)
        x = self.classifier(x)
        return torch.flatten(x, 1)