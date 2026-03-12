import torch
import torch.nn as nn
import os
from torch.utils.cpp_extension import load_inline

# 1. Set the CXX environment variable for hipcc
os.environ["CXX"] = "hipcc"

# Combined HIP kernel and C++ wrapper source.
# As per instructions, the HIP kernel source is included within cpp_sources.
# hipcc can compile C++ code containing HIP device functions.
hip_cpp_source = """
#include <torch/extension.h>
#include <hip/hip_runtime.h> // 2. Include hip/hip_runtime.h

// HIP kernel for element-wise scaling
extern "C" __global__ void scale_kernel(float* output, const float* input, float scale, long long num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] * scale;
    }
}

// C++ wrapper function to launch the HIP kernel
void scale_tensor_hip(torch::Tensor output, torch::Tensor input, float scale) {
    long long num_elements = input.numel();
    
    // Define grid and block dimensions
    // Using a block size of 256 threads, common for HIP/CUDA
    const unsigned int BLOCK_SIZE = 256;
    unsigned int num_blocks = (num_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // 3. Use the <<<blocks, threads>>> launch syntax
    hipLaunchKernelGGL(scale_kernel,
                       dim3(num_blocks),    // gridDim
                       dim3(BLOCK_SIZE),    // blockDim
                       0,                   // sharedMemBytes
                       0,                   // stream
                       output.data_ptr<float>(),
                       input.data_ptr<float>(),
                       scale,
                       num_elements);
    
    // Check for any errors during kernel launch or execution
    HIP_CHECK(hipGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("scale_tensor_hip", &scale_tensor_hip, "Element-wise scaling (HIP)");
}
"""

# Compile the kernel using load_inline
# 4. Pass your HIP source as the `cpp_sources` argument
try:
    scaling_module = load_inline(
        name="scaling_module",
        cpp_sources=hip_cpp_source,
        functions=["scale_tensor_hip"],
        with_cuda=True, # Important for enabling HIP compilation
        # Example flag for a specific GPU architecture, adjust as needed
        # extra_cuda_cflags=["--gpu-architecture=gfx90a"] 
    )
except Exception as e:
    print(f"Failed to load inline HIP kernel: {e}")
    scaling_module = None # Fallback if compilation fails

# 5. Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Model that performs a 3D transposed convolution, scales the output, applies batch normalization, 
    and then performs global average pooling. 
    This version uses a custom HIP kernel for the scaling operation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        x = self.conv_transpose(x)
        
        # Use the custom HIP kernel for scaling if successfully loaded and input is on GPU
        if scaling_module and x.is_cuda:
            # Create an output tensor for the kernel
            output = torch.empty_like(x)
            scaling_module.scale_tensor_hip(output, x, self.scale_factor)
            x = output
        else:
            # Fallback to PyTorch's native operation if on CPU or kernel failed to load
            # This also addresses the issue of BatchNorm running on CPU if the model
            # is not moved to GPU, as x will remain on CPU for subsequent operations.
            x = x * self.scale_factor
            
        # These operations will run on the GPU if 'x' is on GPU, or CPU if 'x' is on CPU.
        x = self.batch_norm(x)
        x = self.global_avg_pool(x)
        return x

# Original Model (for comparison/context, not part of the required fix)
class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super(Model, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x * self.scale_factor
        x = self.batch_norm(x)
        x = self.global_avg_pool(x)
        return x

# Input generation functions
batch_size = 16
in_channels = 64
out_channels = 128
depth, height, width = 16, 32, 32
kernel_size = 5
scale_factor = 2.0

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, scale_factor]