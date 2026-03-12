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
#include <cmath>             // For sqrtf

// Fused kernel for Instance Normalization and element-wise division.
// It processes NCHW tensors (N, C, H, W).
// For each (N, C) slice, it calculates mean and variance over (H, W) spatial dimensions,
// normalizes the slice, and then divides by a constant value.
__global__ void fused_instance_norm_divide_kernel(const float* input, float* output,
                                                  float divide_by_val, float epsilon_val,
                                                  int N, int C, int H, int W) {
    // Each block processes one (N, C) slice (i.e., one channel of one image in the batch)
    int nc_idx = blockIdx.x; 

    // Calculate N and C indices for the current slice
    int n = nc_idx / C;
    int c = nc_idx % C;

    // Calculate the total number of spatial elements in one (H, W) slice
    long long spatial_elements_per_slice = (long long)H * W;

    // Calculate the starting index for the current (N, C) slice in the input tensor (NCHW format)
    long long input_slice_offset = (long long)n * C * spatial_elements_per_slice + (long long)c * spatial_elements_per_slice;

    // Dynamically allocated shared memory for reduction.
    // s_data[0...blockDim.x-1] will be used for reduction sums.
    // The size is passed via the third argument to the kernel launch (shared_mem_bytes).
    extern __shared__ float s_data[]; 

    // --- Pass 1: Calculate sum for mean ---
    float thread_partial_sum = 0.0f;
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        thread_partial_sum += input[input_slice_offset + i];
    }

    s_data[threadIdx.x] = thread_partial_sum;
    __syncthreads(); // Ensure all partial sums are written to shared memory

    // Perform parallel reduction in shared memory to get total sum
    // This reduction assumes blockDim.x is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    float mean_val;
    // Only the first thread (threadIdx.x == 0) calculates the final mean and stores it
    if (threadIdx.x == 0) {
        mean_val = s_data[0] / spatial_elements_per_slice;
        s_data[0] = mean_val; // Store the computed mean in shared memory for all threads to access
    }
    __syncthreads(); // Ensure the mean_val is available to all threads in the block
    mean_val = s_data[0]; // All threads read the mean from shared memory


    // --- Pass 2: Calculate sum of squared differences for variance ---
    float thread_partial_sum_sq_diff = 0.0f;
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        float val = input[input_slice_offset + i];
        thread_partial_sum_sq_diff += (val - mean_val) * (val - mean_val);
    }

    s_data[threadIdx.x] = thread_partial_sum_sq_diff; // Overwrite previous sum with sum_sq_diff
    __syncthreads(); // Ensure all partial sum_sq_diffs are written to shared memory

    // Perform parallel reduction in shared memory to get total sum of squared differences
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    float std_dev_val;
    // Only the first thread (threadIdx.x == 0) calculates the final std_dev and stores it
    if (threadIdx.x == 0) {
        float variance_val = s_data[0] / spatial_elements_per_slice;
        std_dev_val = sqrtf(variance_val + epsilon_val);
        s_data[0] = std_dev_val; // Store the computed std_dev in shared memory for all threads to access
    }
    __syncthreads(); // Ensure the std_dev_val is available to all threads in the block
    std_dev_val = s_data[0]; // All threads read the std_dev from shared memory


    // --- Pass 3: Normalize and Divide ---
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        float val = input[input_slice_offset + i];
        output[input_slice_offset + i] = ((val - mean_val) / std_dev_val) / divide_by_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_instance_norm_divide_hip(torch::Tensor input, float divide_by_val, float epsilon_val) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4-dimensional (N, C, H, W)");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Output tensor will have the same shape as input and be on the same device
    torch::Tensor output = torch::empty_like(input);

    // Each block processes one (N, C) pair. So, num_blocks = N * C.
    int num_nc_pairs = N * C; 
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    int num_blocks = num_nc_pairs; 

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // CRITICAL RULE 3: <<<blocks, threads, shared_mem_size>>> launch syntax
    hipLaunchKernelGGL(fused_instance_norm_divide_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0, // 0 for default stream
                       input.data_ptr<float>(),     // Pointer to input data
                       output.data_ptr<float>(),    // Pointer to output data
                       divide_by_val,               // Constant to divide by
                       epsilon_val,                 // Epsilon for InstanceNorm
                       N, C, H, W                   // Dimensions passed to the kernel
    );
    // hipLaunchKernelGGL is the preferred way for HIP kernels, replacing the CUDA-style <<<>>> operator.

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_instance_norm_divide_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_instance_norm_divide_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
    # extra_hip_cflags=["--gpu-architecture=gfx90a"] # Example if you need specific GPU architecture flags
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused Instance Normalization and division
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Store the division constant
        self.divide_by = divide_by
        # InstanceNorm2d in PyTorch has default affine=False, track_running_stats=False, eps=1e-05
        # We are fusing the core normalization logic.
        # If affine=True was needed, we would pass weight/bias tensors to the kernel.
        self.epsilon = 1e-05 # Default epsilon for InstanceNorm2d

        # No need to instantiate nn.InstanceNorm2d as its functionality is fused into the kernel.
        
        # Store a reference to the fused HIP operation
        self.fused_instance_norm_divide_op = fused_ops.fused_instance_norm_divide_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x) # FIX: This line was incomplete in the previous attempt.
        
        # Call the fused HIP kernel for instance normalization and division
        x = self.fused_instance_norm_divide_op(x, self.divide_by, self.epsilon)
        return x

# --- Original PyTorch architecture (for reference and testing) ---
class Model(nn.Module):
    """
    Simple model that performs a convolution, applies Instance Normalization, and divides by a constant.
    """
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super(Model, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by

    def forward(self, x):
        x = self.conv(x)
        x = self.instance_norm(x)
        x = x / self.divide_by
        return x

# --- Example usage and verification ---
if __name__ == "__main__":
    batch_size = 2 # Reduced for easier debugging if needed
    in_channels  = 3  
    out_channels = 6  
    height = width = 32  # Reduced for faster execution
    kernel_size = 3
    divide_by = 2.0

    # Get inputs
    input_tensor = torch.rand(batch_size, in_channels, height, width, device='cuda')

    # Original Model
    model_orig = Model(in_channels, out_channels, kernel_size, divide_by).cuda()
    model_orig.eval() # Set to eval mode to ensure no dropout/batchnorm training effects

    # Optimized Model
    model_new = ModelNew(in_channels, out_channels, kernel_size, divide_by)
    model_new.eval()

    # To ensure consistent comparison, copy convolution weights from original to new model
    model_new.conv.weight.data.copy_(model_orig.conv.weight.data)
    if model_orig.conv.bias is not None:
        model_new.conv.bias.data.copy_(model_orig.conv.bias.data)

    print("Running original model...")
    with torch.no_grad():
        output_orig = model_orig(input_tensor)
    print("Original model output shape:", output_orig.shape)

    print("Running optimized model...")
    with torch.no_grad():
        output_new = model_new(input_tensor)
    print("Optimized model output shape:", output_new.shape)

    # Compare results
    tolerance = 1e-4 # Increased tolerance slightly for float comparisons
    if torch.allclose(output_orig, output_new, atol=tolerance, rtol=tolerance):
        print("\nOutputs match between original and optimized models! (Max diff: {:.6f})".format(torch.max(torch.abs(output_orig - output_new))))
    else:
        print("\nWARNING: Outputs DO NOT match between original and optimized models!")
        max_diff = torch.max(torch.abs(output_orig - output_new))
        print(f"Max absolute difference: {max_diff}")
        # Optionally print differences for inspection
        # print("Original output sample:\n", output_orig[0, 0, :2, :2])
        # print("New output sample:\n", output_new[0, 0, :2, :2])
        # print("Difference sample:\n", (output_orig - output_new)[0, 0, :2, :2])

    # Benchmarking (optional)
    print("\n--- Benchmarking ---")
    num_runs = 100
    
    # Warm-up runs
    for _ in range(10):
        _ = model_orig(input_tensor)
        _ = model_new(input_tensor)
    
    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(num_runs):
        _ = model_orig(input_tensor)
    end_event.record()
    torch.cuda.synchronize()
    time_orig = start_event.elapsed_time(end_event) / num_runs
    print(f"Original model average time: {time_orig:.4f} ms")

    start_event.record()
    for _ in range(num_runs):
        _ = model_new(input_tensor)
    end_event.record()
    torch.cuda.synchronize()
    time_new = start_event.elapsed_time(end_event) / num_runs
    print(f"Optimized model average time: {time_new:.4f} ms")

    if time_new < time_orig:
        print(f"Optimized model is {time_orig / time_new:.2f}x faster!")
    else:
        print("Optimized model is not faster than original (or is slower).")