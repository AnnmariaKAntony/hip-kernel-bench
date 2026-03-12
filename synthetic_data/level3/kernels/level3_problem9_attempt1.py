import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code for fused element-wise addition and ReLU activation
fused_add_relu_cpp_source = """
// CRITICAL RULE 2: Include hip_runtime.h for HIP API
#include <hip/hip_runtime.h>
#include <cstdio> // For fprintf and stderr for hipGetLastError
#include <torch/extension.h> // Required for torch::Tensor operations in the C++ wrapper

// Kernel for element-wise addition followed by ReLU activation
// Computes: out_ptr[idx] = max(0.0f, a_ptr[idx] + b_ptr[idx])
__global__ void add_relu_kernel(const float* a_ptr, const float* b_ptr, float* out_ptr, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float sum = a_ptr[idx] + b_ptr[idx];
        out_ptr[idx] = (sum > 0.0f) ? sum : 0.0f;
    }
}

// C++ wrapper function to launch the HIP kernel
torch::Tensor add_relu_hip(torch::Tensor a, torch::Tensor b) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    a = a.contiguous();
    b = b.contiguous();

    // Get the total number of elements
    int size = a.numel();

    // Create the output tensor on the same device and with the same data type as input 'a'
    auto out = torch::zeros_like(a);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    // Calculate grid dimensions to cover all elements
    int num_blocks = (size + block_size - 1) / block_size;

    // CRITICAL RULE 3: Use the <<<blocks, threads>>> launch syntax
    add_relu_kernel<<<num_blocks, block_size>>>(
        a.data_ptr<float>(), // Pointer to the first input tensor data
        b.data_ptr<float>(), // Pointer to the second input tensor data
        out.data_ptr<float>(), // Pointer to the output tensor data
        size // Total number of elements
    );

    // Check for any HIP errors after kernel launch
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "HIP error in add_relu_hip: %s\\n", hipGetErrorString(err));
        // A more robust error handling for PyTorch extensions would be AT_HIP_CHECK(hipGetLastError());
        // which throws a C++ exception that PyTorch can catch and convert to a Python RuntimeError.
        AT_ERROR("HIP kernel launch failed: %s", hipGetErrorString(err));
    }

    return out;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources (as a string or list of strings)
fused_add_relu = load_inline(
    name="fused_add_relu_extension",
    cpp_sources=fused_add_relu_cpp_source,
    functions=["add_relu_hip"],
    verbose=True, # Set to True for detailed compilation output
)

class BasicBlockNew(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        """
        :param in_channels: Number of input channels
        :param out_channels: Number of output channels
        :param stride: Stride for the first convolutional layer
        :param downsample: Downsample layer for the shortcut connection
        """
        super(BasicBlockNew, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True) # This ReLU remains native for the first activation
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.stride = stride
        # Store the custom fused operation loaded from the HIP source
        self.fused_add_relu_op = fused_add_relu

    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, in_channels, height, width)
        :return: Output tensor, shape (batch_size, out_channels, height, width)
        """
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out) # First ReLU remains a native PyTorch operation

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        # Fuse the final element-wise addition and ReLU activation using the custom HIP kernel
        out = self.fused_add_relu_op.add_relu_hip(out, identity)

        return out

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        """
        :param num_classes: Number of output classes
        """
        super(ModelNew, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Use BasicBlockNew for layer construction
        self.layer1 = self._make_layer(BasicBlockNew, 64, 2, stride=1)
        self.layer2 = self._make_layer(BasicBlockNew, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlockNew, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlockNew, 512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlockNew.expansion, num_classes) # Ensure expansion is from BasicBlockNew

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, 3, height, width)
        :return: Output tensor, shape (batch_size, num_classes)
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x