import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code for fused scaling and clamping
hip_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs
#include <cmath>             // For fminf, fmaxf

// Fused kernel for performing element-wise scaling and clamping.
// It processes NCHW tensors (N, C, H, W).
// For each element x[n, c, h, w], it computes clamp(x[n, c, h, w] * scale[c], clamp_min, clamp_max).
__global__ void fused_scale_clamp_kernel(const float* input, float* output,
                                       const float* scale, float clamp_min, float clamp_max,
                                       int N, int C, int H, int W) {
    long long total_elements = (long long)N * C * H * W;
    // Calculate the global index for the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // So, c_idx = (idx / (H * W)) % C;
        long long spatial_elements_per_channel = (long long)H * W;
        int c_idx = (idx / spatial_elements_per_channel) % C;

        float val = input[idx];

        // 1. Apply channel-wise scaling
        val = val * scale[c_idx];

        // 2. Apply clamping
        val = fmaxf(fminf(val, clamp_max), clamp_min);
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_scale_clamp_hip(torch::Tensor input, torch::Tensor scale, float clamp_min, float clamp_max) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(scale.is_cuda(), "Scale tensor must be on GPU");

    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(scale.is_floating_point(), "Scale tensor must be a floating-point type");

    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(scale.dtype() == torch::kFloat32, "Scale tensor must be float32");

    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4-dimensional (N, C, H, W)");
    TORCH_CHECK(scale.dim() == 3, "Scale tensor must be 3-dimensional (C, 1, 1) or (C, 0, 0)"); // (C,1,1) is standard, (C) is also fine for 1D
    
    // Ensure scale's first dimension matches input's channel dimension
    TORCH_CHECK(scale.size(0) == input.size(1), "Scale channels must match input channels");
    // Ensure scale's other dimensions are 1 for broadcasting, or 0 if it's a 1D tensor viewed as 3D (C,0,0)
    TORCH_CHECK((scale.size(1) == 1 && scale.size(2) == 1) or (scale.size(1) == 0 && scale.size(2) == 0), 
                "Scale spatial dimensions must be 1x1 for broadcasting or be effectively 1D");


    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    long long total_elements = (long long)N * C * H * W;
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_scale_clamp_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       input.data_ptr<float>(),           // Pointer to input data
                       output.data_ptr<float>(),          // Pointer to output data
                       scale.data_ptr<float>(),           // Pointer to scale data (indexed by channel)
                       clamp_min,                         // Clamp min value
                       clamp_max,                         // Clamp max value
                       N, C, H, W                         // Dimensions passed to the kernel
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_scale_clamp_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_scale_clamp_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs convolution, group normalization,
    then a fused scaling and clamping operation using a custom HIP kernel,
    and finally max pooling.
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        # Initialize the 2D convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the group normalization layer and move it to the GPU
        self.group_norm = nn.GroupNorm(num_groups, out_channels).cuda()
        
        # Store the learnable scale parameter and move it to the GPU
        # It's crucial that this parameter is on the GPU for the HIP kernel to access its data_ptr
        self.scale = nn.Parameter(torch.ones(scale_shape)).cuda()
        
        # Initialize the MaxPool2d layer and move it to the GPU
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size).cuda()
        
        # Store the clamp values
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        
        # Store a reference to the fused HIP operation
        self.fused_scale_clamp_op = fused_ops.fused_scale_clamp_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 2D convolution operation
        x = self.conv(x)
        
        # Apply Group Normalization
        x = self.group_norm(x)
        
        # Call the fused HIP kernel for scaling and clamping
        x = self.fused_scale_clamp_op(x, self.scale, self.clamp_min, self.clamp_max)
        
        # Perform max-pooling operation
        x = self.maxpool(x)
        
        return x