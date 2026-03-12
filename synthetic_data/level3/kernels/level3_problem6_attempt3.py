import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code for concatenation along the channel dimension
concatenate_channels_cpp_source = """
// CRITICAL RULE 2: Include hip_runtime.h for HIP API
#include <hip/hip_runtime.h>
#include <cstdio> // For fprintf and stderr for hipGetLastError
#include <torch/extension.h> // Required for torch::Tensor operations in the C++ wrapper

// Kernel for concatenation along dimension 1 (channels)
// This kernel assumes NCHW format for all input and output tensors.
// Each thread processes one element in the output tensor.
__global__ void concatenate_channels_kernel(
    const float* branch1x1_ptr, int C1,
    const float* branch3x3_ptr, int C2,
    const float* branch5x5_ptr, int C3,
    const float* branch_pool_ptr, int C4,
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

        // Determine which branch this output channel belongs to and copy the value
        if (c_out < C1) {
            // Belongs to branch1x1
            int c_in = c_out;
            // Calculate index in the source tensor (b_out, c_in, h_out, w_out)
            // Index: b_out * (C * H * W) + c_in * (H * W) + h_out * W + w_out
            int input_idx = b_out * C1 * spatial_stride + c_in * spatial_stride + h_out * W + w_out;
            out_ptr[idx] = branch1x1_ptr[input_idx];
        } else if (c_out < C1 + C2) {
            // Belongs to branch3x3
            int c_in = c_out - C1;
            int input_idx = b_out * C2 * spatial_stride + c_in * spatial_stride + h_out * W + w_out;
            out_ptr[idx] = branch3x3_ptr[input_idx];
        } else if (c_out < C1 + C2 + C3) {
            // Belongs to branch5x5
            int c_in = c_out - (C1 + C2);
            int input_idx = b_out * C3 * spatial_stride + c_in * spatial_stride + h_out * W + w_out;
            out_ptr[idx] = branch5x5_ptr[input_idx];
        } else { // c_out >= C1 + C2 + C3
            // Belongs to branch_pool
            int c_in = c_out - (C1 + C2 + C3);
            int input_idx = b_out * C4 * spatial_stride + c_in * spatial_stride + h_out * W + w_out;
            out_ptr[idx] = branch_pool_ptr[input_idx];
        }
    }
}

// C++ wrapper function to launch the HIP kernel
torch::Tensor concatenate_channels_hip(
    torch::Tensor branch1x1,
    torch::Tensor branch3x3,
    torch::Tensor branch5x5,
    torch::Tensor branch_pool) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    // .contiguous() creates a copy if not already contiguous, which might incur overhead.
    // For performance, ensure upstream operations produce contiguous tensors if possible.
    branch1x1 = branch1x1.contiguous();
    branch3x3 = branch3x3.contiguous();
    branch5x5 = branch5x5.contiguous();
    branch_pool = branch_pool.contiguous();

    // Get dimensions from the input tensors
    // All branches must have the same B, H, W
    int B = branch1x1.size(0);
    int C1 = branch1x1.size(1);
    int H = branch1x1.size(2);
    int W = branch1x1.size(3);

    int C2 = branch3x3.size(1);
    int C3 = branch5x5.size(1);
    int C4 = branch_pool.size(1);

    int total_C = C1 + C2 + C3 + C4;

    // Create the output tensor on the same device and with the same data type as input 'branch1x1'
    auto out = torch::zeros({B, total_C, H, W}, branch1x1.options());

    // Define block and grid dimensions for kernel launch
    int total_elements = B * total_C * H * W;
    const int block_size = 256; // A common block size, adjust for optimal performance
    // Calculate grid dimensions to cover all elements
    int num_blocks = (total_elements + block_size - 1) / block_size;

    // CRITICAL RULE 3: Use the <<<blocks, threads>>> launch syntax
    concatenate_channels_kernel<<<num_blocks, block_size>>>(
        branch1x1.data_ptr<float>(), C1,
        branch3x3.data_ptr<float>(), C2,
        branch5x5.data_ptr<float>(), C3,
        branch_pool.data_ptr<float>(), C4,
        out.data_ptr<float>(),
        B, H, W, total_C
    );

    // Check for any HIP errors after kernel launch
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "HIP error in concatenate_channels_hip: %s\\n", hipGetErrorString(err));
        // A more robust error handling for PyTorch extensions would be AT_HIP_CHECK(hipGetLastError());
        // which throws a C++ exception that PyTorch can catch and convert to a Python RuntimeError.
        AT_ERROR("HIP kernel launch failed: %s", hipGetErrorString(err));
    }

    return out;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources (as a list)
fused_cat_channels = load_inline(
    name="concatenate_channels_extension",
    cpp_sources=[concatenate_channels_cpp_source], # cpp_sources should be a list
    functions=["concatenate_channels_hip"],
    verbose=True, # Set to True for detailed compilation output
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    def __init__(self, in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj):
        """
        :param in_channels: Number of input channels
        :param out_1x1: Number of output channels for the 1x1 convolution
        :param reduce_3x3: Number of output channels for the 1x1 reduction before 3x3 convolution
        :param out_3x3: Number of output channels for the 3x3 convolution
        :param reduce_5x5: Number of output channels for the 1x1 reduction before 5x5 convolution
        :param out_5x5: Number of output channels for the 5x5 convolution
        :param pool_proj: Number of output channels for the pooling projection
        """
        super(ModelNew, self).__init__()
        
        # 1x1 convolution branch
        self.branch1x1 = nn.Conv2d(in_channels, out_1x1, kernel_size=1)
        
        # 3x3 convolution branch
        self.branch3x3 = nn.Sequential(
            nn.Conv2d(in_channels, reduce_3x3, kernel_size=1),
            nn.Conv2d(reduce_3x3, out_3x3, kernel_size=3, padding=1)
        )
        
        # 5x5 convolution branch
        self.branch5x5 = nn.Sequential(
            nn.Conv2d(in_channels, reduce_5x5, kernel_size=1), # Corrected typo: reduce_5x3 -> reduce_5x5
            nn.Conv2d(reduce_5x5, out_5x5, kernel_size=5, padding=2)
        )
        
        # Max pooling branch
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1)
        )
    
    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, in_channels, height, width)
        :return: Output tensor, shape (batch_size, out_channels, height, width)
        """
        branch1x1 = self.branch1x1(x)
        branch3x3 = self.branch3x3(x)
        branch5x5 = self.branch5x5(x)
        branch_pool = self.branch_pool(x)
        
        # Use the custom HIP kernel for concatenation
        return fused_cat_channels.concatenate_channels_hip(branch1x1, branch3x3, branch5x5, branch_pool)

# Test code (as provided in the problem description)
in_channels = 480
out_1x1 = 192
reduce_3x3 = 96
out_3x3 = 208
reduce_5x5 = 16
out_5x5 = 48
pool_proj = 64
batch_size = 10
height = 224
width = 224

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width, device='cuda')] # Ensure inputs are on GPU

def get_init_inputs():
    return [in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj]

if __name__ == '__main__':
    # Instantiate original model for comparison
    model_orig = Model(in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj).cuda()
    model_new = ModelNew(in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj).cuda()

    # Ensure weights are the same for comparison
    # This is a basic attempt to copy weights for comparison, may need more sophisticated mapping
    model_new.branch1x1.load_state_dict(model_orig.branch1x1.state_dict())
    model_new.branch3x3.load_state_dict(model_orig.branch3x3.state_dict())
    model_new.branch5x5.load_state_dict(model_orig.branch5x5.state_dict())
    model_new.branch_pool.load_state_dict(model_orig.branch_pool.state_dict())

    inputs = get_inputs()[0] # Get the input tensor

    # Forward pass with original model
    output_orig = model_orig(inputs)
    print("Original model output shape:", output_orig.shape)

    # Forward pass with new model
    output_new = model_new(inputs)
    print("New model output shape:", output_new.shape)

    # Verify correctness
    assert torch.allclose(output_orig, output_new, atol=1e-5), "Outputs do not match!"
    print("Outputs match between original and new model!")