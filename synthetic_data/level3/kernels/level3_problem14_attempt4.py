import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code for concatenating two tensors along the channel dimension
cat_two_tensors_channels_cpp_source = """
// CRITICAL RULE 2: Include hip_runtime.h for HIP API
#include <hip/hip_runtime.h>
#include <cstdio> // For fprintf and stderr for hipGetLastError
#include <torch/extension.h> // Required for torch::Tensor operations in the C++ wrapper

// Kernel for concatenating two NCHW tensors along dimension 1 (channels).
// This kernel copies elements from tensor 'a' and tensor 'b' into an output tensor 'out'.
// Each thread processes one element in the output tensor.
__global__ void cat_two_tensors_channels_kernel(
    const float* a_ptr, int C_a, // Pointer to data of tensor A, and its channel count
    const float* b_ptr, int C_b, // Pointer to data of tensor B, and its channel count
    float* out_ptr,              // Pointer to data of the output tensor
    int B, int H, int W) {       // Batch size, Height, Width (assumed same for A, B, Out)

    // Total channels in the output tensor
    int C_out = C_a + C_b;
    // Total number of elements in the output tensor
    int total_elements_out = B * C_out * H * W;

    // Calculate global flattened index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure the thread index is within the bounds of the output tensor
    if (idx < total_elements_out) {
        // Decompose the flattened index into B, C, H, W coordinates for the OUTPUT tensor
        // These calculations assume row-major (C-style) indexing for a flattened tensor
        int w_out = idx % W;
        int h_out = (idx / W) % H;
        int c_out = (idx / (W * H)) % C_out;
        int b_out = idx / (C_out * H * W);

        // Pre-calculate spatial stride (H * W) for NCHW indexing
        int spatial_stride = H * W;

        // Determine which input tensor (A or B) the current output channel 'c_out' belongs to
        if (c_out < C_a) {
            // Belongs to tensor A. Calculate corresponding channel index in A.
            int c_in_a = c_out;
            // Calculate index in the source tensor A: b_out * (C_a * H * W) + c_in_a * (H * W) + h_out * W + w_out
            int input_idx_a = b_out * C_a * spatial_stride + c_in_a * spatial_stride + h_out * W + w_out;
            out_ptr[idx] = a_ptr[input_idx_a];
        } else {
            // Belongs to tensor B. Calculate corresponding channel index in B.
            int c_in_b = c_out - C_a; // Adjust channel index for tensor B
            // Calculate index in the source tensor B: b_out * (C_b * H * W) + c_in_b * (H * W) + h_out * W + w_out
            int input_idx_b = b_out * C_b * spatial_stride + c_in_b * spatial_stride + h_out * W + w_out;
            out_ptr[idx] = b_ptr[input_idx_b];
        }
    }
}

// C++ wrapper function to launch the HIP kernel
torch::Tensor cat_two_tensors_channels_hip(torch::Tensor a, torch::Tensor b) {
    // Ensure input tensors are contiguous in memory.
    // .contiguous() creates a copy if the tensor is not already contiguous,
    // which is crucial for correct pointer arithmetic within the kernel.
    // Moving to device if not already there, and ensuring float type.
    a = a.to(torch::kFloat).contiguous();
    b = b.to(torch::kFloat).contiguous();

    // Get dimensions from the input tensors.
    // We assume B, H, W are the same for both input tensors.
    int B = a.size(0);
    int C_a = a.size(1);
    int H = a.size(2);
    int W = a.size(3);

    int C_b = b.size(1); // Channel count for tensor B

    int C_out = C_a + C_b; // Total channels for the output tensor

    // Create the output tensor. Use torch::empty for performance as its contents will be fully overwritten.
    // The output tensor will have the same device and data type as input 'a'.
    auto out = torch::empty({B, C_out, H, W}, a.options());

    // Define block and grid dimensions for the kernel launch.
    // A common block size is 256 threads. This can be tuned for optimal performance.
    int total_elements = B * C_out * H * W;
    const int block_size = 256;
    // Calculate the number of blocks needed to cover all elements.
    int num_blocks = (total_elements + block_size - 1) / block_size;

    // CRITICAL RULE 3: Use the <<<blocks, threads>>> launch syntax
    cat_two_tensors_channels_kernel<<<num_blocks, block_size>>>(
        a.data_ptr<float>(), C_a,         // Pointers and dimensions for tensor A
        b.data_ptr<float>(), C_b,         // Pointers and dimensions for tensor B
        out.data_ptr<float>(),            // Pointer to output data
        B, H, W                           // Batch, Height, Width dimensions
    );

    // Check for any HIP errors after kernel launch for debugging.
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "HIP error in cat_two_tensors_channels_hip: %s\\n", hipGetErrorString(err));
        // AT_ERROR throws a C++ exception which PyTorch converts to a Python RuntimeError.
        AT_ERROR("HIP kernel launch failed: %s", hipGetErrorString(err));
    }

    return out;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources (as a list)
fused_cat_two_tensors = load_inline(
    name="cat_two_tensors_channels_extension",
    cpp_sources=[cat_two_tensors_channels_cpp_source],
    functions=["cat_two_tensors_channels_hip"],
    verbose=True, # Set to True for detailed compilation output
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
        """
        :param num_layers: The number of layers in the dense block
        :param num_input_features: The number of input feature maps
        :param growth_rate: The growth rate for the dense block (new features added per layer)
        """
        super(ModelNew, self).__init__()
        
        self.num_layers = num_layers
        self.num_input_features = num_input_features
        self.growth_rate = growth_rate

        layers = []
        current_input_channels = num_input_features
        for i in range(num_layers):
            # Each layer's input features grow based on previous concatenations
            layers.append(self._make_layer(current_input_channels, growth_rate))
            current_input_channels += growth_rate # Update for the next layer's input
        self.layers = nn.ModuleList(layers)
        
        # Store the custom fused concatenation operation
        self.cat_op = fused_cat_two_tensors.cat_two_tensors_channels_hip

    def _make_layer(self, in_features: int, growth_rate: int):
        """
        Creates a single layer with BatchNorm, ReLU, Conv2D.
        Dropout(0.0) is a no-op and is removed for efficiency.
        """
        return nn.Sequential(
            nn.BatchNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_features, growth_rate, kernel_size=3, padding=1, bias=False)
        )
    
    def forward(self, x):
        """
        :param x: Input tensor of shape (batch_size, num_input_features, height, width)
        :return: Concatenated output tensor with shape (batch_size, num_output_features, height, width)
        """
        # The original model's forward method involved repeatedly concatenating a growing list of features:
        # features = [x]
        # for layer in self.layers:
        #     new_feature = layer(x)
        #     features.append(new_feature)
        #     x = torch.cat(features, 1)  # This is the bottleneck

        # Optimized forward:
        # Instead of managing a list and concatenating all elements each time,
        # we directly update 'x' by concatenating the current 'x' with the 'new_feature'
        # using our custom HIP kernel. This avoids repeated copies of already concatenated data.
        for layer in self.layers:
            new_feature = layer(x)
            # Use the custom HIP concatenation operation to append new_feature to x
            x = self.cat_op(x, new_feature) 
        return x

# Helper functions for context and testing (unchanged from original problem)
batch_size = 10
num_layers = 6
num_input_features = 32
growth_rate = 32
height, width = 224, 224

def get_inputs():
    # Ensure input is on 'cuda' (or 'hip') device for the kernel to run
    return [torch.rand(batch_size, num_input_features, height, width, device='cuda')]

def get_init_inputs():
    return [num_layers, num_input_features , growth_rate]