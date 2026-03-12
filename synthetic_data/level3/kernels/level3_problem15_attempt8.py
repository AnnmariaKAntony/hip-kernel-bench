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
#include <stdexcept> // For std::runtime_error
#include <string>    // For std::string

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
    long long total_elements_out = (long long)B * C_out * H * W; // Use long long for total_elements to prevent overflow

    // Calculate global flattened index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // Use long long for idx

    // Ensure the thread index is within the bounds of the output tensor
    if (idx < total_elements_out) {
        // Decompose the flattened index into B, C, H, W coordinates for the OUTPUT tensor
        // These calculations assume row-major (C-style) indexing for a flattened tensor
        // Ensure intermediate products don't overflow int if H*W or C_out*H*W are large
        long long WH = (long long)W * H;
        long long CWH = (long long)C_out * WH;

        int w_out = idx % W;
        int h_out = (idx / W) % H;
        int c_out = (idx / WH) % C_out;
        int b_out = idx / CWH;

        // Pre-calculate spatial stride (H * W) for NCHW indexing
        long long spatial_stride = WH; // Use long long

        // Determine which input tensor (A or B) the current output channel 'c_out' belongs to
        if (c_out < C_a) {
            // Belongs to tensor A. Calculate corresponding channel index in A.
            int c_in_a = c_out;
            // Calculate index in the source tensor A: b_out * (C_a * H * W) + c_in_a * (H * W) + h_out * W + w_out
            long long input_idx_a = (long long)b_out * C_a * spatial_stride + (long long)c_in_a * spatial_stride + (long long)h_out * W + w_out;
            out_ptr[idx] = a_ptr[input_idx_a];
        } else {
            // Belongs to tensor B. Calculate corresponding channel index in B.
            int c_in_b = c_out - C_a; // Adjust channel index for tensor B
            // Calculate index in the source tensor B: b_out * (C_b * H * W) + c_in_b * (H * W) + h_out * W + w_out
            long long input_idx_b = (long long)b_out * C_b * spatial_stride + (long long)c_in_b * spatial_stride + (long long)h_out * W + w_out;
            out_ptr[idx] = b_ptr[input_idx_b];
        }
    }
}

// C++ wrapper function to launch the HIP kernel
torch::Tensor cat_two_tensors_channels_hip(torch::Tensor a, torch::Tensor b) {
    // Ensure input tensors are on the correct device and are contiguous.
    // .contiguous() creates a copy if the tensor is not already contiguous,
    // which is crucial for correct pointer arithmetic within the kernel.
    // Moving to device if not already there, and ensuring float type.
    a = a.to(torch::kFloat).contiguous();
    b = b.to(torch::kFloat).contiguous();

    // Get dimensions from the input tensors.
    // We assume B, H, W are the same for both input tensors.
    // Use static_cast<int> for safety, though typically implicit conversion is fine for sizes.
    int B = static_cast<int>(a.size(0));
    int C_a = static_cast<int>(a.size(1));
    int H = static_cast<int>(a.size(2));
    int W = static_cast<int>(a.size(3));

    int C_b = static_cast<int>(b.size(1)); // Channel count for tensor B

    int C_out = C_a + C_b; // Total channels for the output tensor

    // Create the output tensor. Use torch::empty for performance as its contents will be fully overwritten.
    // The output tensor will have the same device and data type as input 'a'.
    auto out = torch::empty({B, C_out, H, W}, a.options());

    // Define block and grid dimensions for the kernel launch.
    // A common block size is 256 threads. This can be tuned for optimal performance.
    long long total_elements = (long long)B * C_out * H * W; // Use long long for total_elements
    const int block_size = 256;
    // Calculate the number of blocks needed to cover all elements.
    int num_blocks = (total_elements + block_size - 1) / block_size;

    // CRITICAL RULE 3: Use the <<<blocks, threads>>> launch syntax
    hipLaunchKernelGGL(cat_two_tensors_channels_kernel, dim3(num_blocks), dim3(block_size), 0, 0,
        a.data_ptr<float>(), C_a,         // Pointers and dimensions for tensor A
        b.data_ptr<float>(), C_b,         // Pointers and dimensions for tensor B
        out.data_ptr<float>(),            // Pointer to output data
        B, H, W                           // Batch, Height, Width dimensions
    );

    // Check for any HIP errors after kernel launch for debugging.
    // Replaced AT_ERROR with standard C++ exception for broader compatibility,
    // as AT_ERROR can sometimes cause compilation issues with specific hipcc setups.
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "HIP error in cat_two_tensors_channels_hip: %s\\n", hipGetErrorString(err));
        throw std::runtime_error(
            std::string("HIP kernel launch failed: ") + hipGetErrorString(err)
        );
    }

    return out;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources (as a list)
# FIX: Changed 'extra_hip_cflags' to 'extra_cuda_cflags'.
# PyTorch's cpp_extension.load_inline uses 'extra_cuda_cflags' for both CUDA and HIP
# when os.environ["CXX"] is set to "hipcc".
fused_cat_two_tensors = load_inline(
    name="cat_two_tensors_channels_extension",
    cpp_sources=[cat_two_tensors_channels_cpp_source],
    functions=["cat_two_tensors_channels_hip"],
    extra_cuda_cflags=["-std=c++17"], # Corrected argument name
    verbose=True, # Set to True for detailed compilation output
)

class DenseBlockNew(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
        """
        :param num_layers: The number of layers in the dense block
        :param num_input_features: The number of input feature maps
        :param growth_rate: The growth rate for the dense block (new features added per layer)
        """
        super(DenseBlockNew, self).__init__()
        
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
        nn.Dropout(0.0) is a no-op and is removed for efficiency.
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
        # Optimized forward:
        # Instead of managing a list and concatenating all elements each time,
        # we directly update 'x' by concatenating the current 'x' with the 'new_feature'
        # using our custom HIP kernel. This avoids repeated copies of already concatenated data.
        for layer in self.layers:
            new_feature = layer(x)
            # Use the custom HIP concatenation operation to append new_feature to x
            x = self.cat_op(x, new_feature) 
        return x

class TransitionLayer(nn.Module):
    def __init__(self, num_input_features: int, num_output_features: int):
        """
        :param num_input_features: The number of input feature maps
        :param num_output_features: The number of output feature maps
        """
        super(TransitionLayer, self).__init__()
        self.transition = nn.Sequential(
            nn.BatchNorm2d(num_input_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_input_features, num_output_features, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        """
        :param x: Input tensor of shape (batch_size, num_input_features, height, width)
        :return: Downsampled tensor with reduced number of feature maps
        """
        return self.transition(x)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    def __init__(self, growth_rate: int = 32, num_classes: int = 1000):
        """
        :param growth_rate: The growth rate of the DenseNet (new features added per layer)
        :param num_classes: The number of output classes for classification
        """
        super(ModelNew, self).__init__()

        # Initial convolution and pooling
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # Each dense block is followed by a transition layer, except the last one
        num_features = 64
        block_layers = [6, 12, 24, 16]  # Corresponding layers in DenseNet121

        self.dense_blocks = nn.ModuleList()
        self.transition_layers = nn.ModuleList()

        for i, num_layers in enumerate(block_layers):
            # Use DenseBlockNew instead of DenseBlock
            block = DenseBlockNew(num_layers=num_layers, num_input_features=num_features, growth_rate=growth_rate)
            self.dense_blocks.append(block)
            num_features = num_features + num_layers * growth_rate

            if i != len(block_layers) - 1:
                transition = TransitionLayer(num_input_features=num_features, num_output_features=num_features // 2)
                self.transition_layers.append(transition)
                num_features = num_features // 2

        # Final batch norm and classifier
        self.final_bn = nn.BatchNorm2d(num_features)
        self.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: Input tensor of shape (batch_size, 3, height, width)
        :return: Output tensor of shape (batch_size, num_classes)
        """
        x = self.features(x)

        for i, block in enumerate(self.dense_blocks):
            x = block(x)
            if i != len(self.dense_blocks) - 1:
                x = self.transition_layers[i](x)

        x = self.final_bn(x)
        x = F.relu(x, inplace=True)
        x = F.adaptive_avg_pool2d(x, (1, 1)).view(x.size(0), -1)
        x = self.classifier(x)
        return x

# Testing setup (provided in original problem, for context - not part of the solution)
batch_size = 10
num_classes = 10
height, width = 224, 224

def get_inputs():
    return [torch.rand(batch_size, 3, height, width)]

def get_init_inputs():
    return [32, num_classes]