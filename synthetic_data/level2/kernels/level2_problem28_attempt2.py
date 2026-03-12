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

// Fused kernel for Instance Normalization, element-wise addition, and element-wise multiplication.
// It processes 2D tensors (N, M).
// For each row (batch element), it calculates mean and variance over the M dimension,
// normalizes the row, then adds `input_y` and multiplies by `input_y`.
__global__ void fused_instance_norm_add_mul_kernel(const float* input_x, const float* input_y, float* output, float eps, int N, int M) {
    // Each block processes one row (batch element)
    int n_idx = blockIdx.x; // Batch index

    if (n_idx < N) {
        // Offset for the current batch item's data
        long long offset = (long long)n_idx * M;

        // Shared memory for reduction (mean and variance).
        // The size is passed via the third argument to the kernel launch (shared_mem_bytes).
        extern __shared__ float s_data[]; 

        // --- Pass 1: Calculate sum for mean ---
        float thread_partial_sum = 0.0f;
        for (int m_idx = threadIdx.x; m_idx < M; m_idx += blockDim.x) {
            thread_partial_sum += input_x[offset + m_idx];
        }

        s_data[threadIdx.x] = thread_partial_sum;
        __syncthreads(); // Ensure all partial sums are written to shared memory

        // Perform parallel reduction in shared memory to get total sum
        // This reduction assumes blockDim.x is a power of 2.
        // It's a common pattern, but for robustness, one might check or use a less optimized reduction for non-power-of-2.
        // Given block_size=256, it's fine.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads(); // Synchronize after each step of reduction
        }

        float mean_val;
        // Only the first thread in the block calculates the final mean and stores it
        if (threadIdx.x == 0) {
            mean_val = s_data[0] / M;
            s_data[0] = mean_val; // Store the computed mean in shared memory for all threads to access
        }
        __syncthreads(); // Ensure the mean_val is available to all threads in the block
        mean_val = s_data[0]; // All threads read the mean from shared memory


        // --- Pass 2: Calculate sum of squared differences for variance ---
        float thread_partial_sum_sq_diff = 0.0f;
        for (int m_idx = threadIdx.x; m_idx < M; m_idx += blockDim.x) {
            float val = input_x[offset + m_idx];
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
        // Only the first thread in the block calculates the final std_dev and stores it
        if (threadIdx.x == 0) {
            float variance_val = s_data[0] / M;
            std_dev_val = sqrtf(variance_val + eps);
            s_data[0] = std_dev_val; // Store the computed std_dev in shared memory for all threads to access
        }
        __syncthreads(); // Ensure the std_dev_val is available to all threads in the block
        std_dev_val = s_data[0]; // All threads read the std_dev from shared memory


        // --- Pass 3: Normalize, Add, and Multiply ---
        for (int m_idx = threadIdx.x; m_idx < M; m_idx += blockDim.x) {
            long long current_global_idx = offset + m_idx;
            float x_val = input_x[current_global_idx];
            float y_val = input_y[current_global_idx];

            float normalized_x = (x_val - mean_val) / std_dev_val;
            float added_val = normalized_x + y_val;
            output[current_global_idx] = added_val * y_val;
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_instance_norm_add_mul_hip(torch::Tensor input_x, torch::Tensor input_y, float eps) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input_x.is_cuda(), "Input_x tensor must be on GPU");
    TORCH_CHECK(input_y.is_cuda(), "Input_y tensor must be on GPU");
    TORCH_CHECK(input_x.is_floating_point(), "Input_x tensor must be a floating-point type");
    TORCH_CHECK(input_y.is_floating_point(), "Input_y tensor must be a floating-point type");
    TORCH_CHECK(input_x.dtype() == torch::kFloat32, "Input_x tensor must be float32");
    TORCH_CHECK(input_y.dtype() == torch::kFloat32, "Input_y tensor must be float32");
    TORCH_CHECK(input_x.dim() == 2, "Input_x tensor must be 2-dimensional (N, M)");
    TORCH_CHECK(input_y.dim() == 2, "Input_y tensor must be 2-dimensional (N, M)");
    TORCH_CHECK(input_x.sizes() == input_y.sizes(), "Input_x and Input_y must have the same shape");

    // Get dimensions of the input tensors
    int N = input_x.size(0); // batch_size
    int M = input_x.size(1); // out_features

    // Output tensor will have the same shape as input_x and be on the same device
    torch::Tensor output = torch::empty_like(input_x);

    // Each block processes one row (batch element). So, num_blocks = N.
    int num_blocks = N; 
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // CRITICAL RULE 3: <<<blocks, threads, shared_mem_size>>> launch syntax
    hipLaunchKernelGGL(fused_instance_norm_add_mul_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0, // 0 for default stream
                       input_x.data_ptr<float>(),     // Pointer to input_x data
                       input_y.data_ptr<float>(),    // Pointer to input_y data
                       output.data_ptr<float>(),    // Pointer to output data
                       eps,                         // Epsilon for InstanceNorm
                       N, M                         // Dimensions passed to the kernel
    );

    return output;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_instance_norm_add_mul_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_instance_norm_add_mul_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a batch matrix multiplication (nn.Linear)
    and then a fused Instance Normalization, addition, and multiplication
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.bmm = nn.Linear(in_features, out_features).cuda()
        # Store the epsilon for Instance Normalization.
        # The 'momentum' parameter is for tracking running stats, which is False by default
        # for nn.InstanceNorm2d, so it's not needed in the forward pass logic of the fused kernel.
        self.eps = eps 
        
        # No need to instantiate nn.InstanceNorm2d as its functionality is fused into the kernel.
        
        # Store a reference to the fused HIP operation
        self.fused_op = fused_ops.fused_instance_norm_add_mul_hip

    def forward(self, x, y):
        # Ensure the input tensors are on the GPU
        # The nn.Linear layer expects its input to be on the same device as itself.
        # The custom HIP kernel also expects its inputs to be on the GPU.
        x = x.cuda()
        y = y.cuda()

        # 1. Batch Matrix Multiplication
        # Output shape: (batch_size, out_features)
        bmm_output = self.bmm(x)

        # 2. Fused Instance Normalization, Addition, and Multiplication
        # The original PyTorch sequence was:
        # x_normalized = self.instance_norm(bmm_output.unsqueeze(1).unsqueeze(1)).squeeze(1).squeeze(1)
        # result = x_normalized + y
        # final_result = result * y
        #
        # Our HIP kernel implements (x - mean)/std_dev + y) * y
        # where mean/std_dev are computed over the last dimension of x (out_features) for each batch item.
        # This matches the behavior of InstanceNorm2d when applied to (N, C, H, W) where H=W=1,
        # and C is the dimension over which normalization occurs.
        # Here, bmm_output is (N, M), so M is the dimension normalized.
        output = self.fused_op(bmm_output, y, self.eps)
        
        return output

# --- Original PyTorch architecture for comparison/testing ---
class Model(nn.Module):
    """
    Model that performs a batch matrix multiplication, instance normalization, summation, residual addition, and multiplication.
    """
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super(Model, self).__init__()
        self.bmm = nn.Linear(in_features, out_features)
        # InstanceNorm2d with track_running_stats=False (default) normalizes per instance per channel.
        # When applied to (N, C, H, W), it normalizes C*H*W for each N.
        # Our usage `x.unsqueeze(1).unsqueeze(1)` makes x effectively (N, out_features, 1, 1).
        # So it normalizes over `out_features * 1 * 1` for each batch item.
        self.instance_norm = nn.InstanceNorm2d(out_features, eps=eps, momentum=momentum)

    def forward(self, x, y):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            y (torch.Tensor): Input tensor of shape (batch_size, out_features).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_features).
        """
        x = self.bmm(x) # (batch_size, out_features)
        # Reshape for InstanceNorm2d: (batch, out_features, 1, 1)
        # Normalize, then reshape back: (batch, out_features)
        x = self.instance_norm(x.unsqueeze(1).unsqueeze(1)).squeeze(1).squeeze(1)
        x = x + y
        x = x * y
        return x

# --- Input generation functions ---
batch_size = 1024  # Increased batch size
in_features = 8192  # Increased input features
out_features = 8192  # Increased output features

def get_inputs():
    # Inputs are CPU tensors initially, will be moved to GPU inside ModelNew.forward
    return [torch.rand(batch_size, in_features), torch.rand(batch_size, out_features)]

def get_init_inputs():
    return [in_features, out_features]

if __name__ == '__main__':
    # Initialize models
    in_feat, out_feat = get_init_inputs()
    
    # Original Model
    model_orig = Model(in_feat, out_feat).cuda() # Move original model to GPU
    model_orig.eval() # Set to eval mode for consistent behavior (no dropout, etc.)

    # Optimized Model
    model_new = ModelNew(in_feat, out_feat) # ModelNew moves its nn.Linear to GPU in __init__
    model_new.eval() # Set to eval mode

    # Ensure weights are the same for comparison
    model_new.bmm.weight.data = model_orig.bmm.weight.data.clone()
    model_new.bmm.bias.data = model_orig.bmm.bias.data.clone()
    
    # InstanceNorm2d in original model does not track running stats by default,
    # so there are no running_mean/running_var to copy.
    # We only need to ensure eps is the same.

    # Get inputs
    input_x_cpu, input_y_cpu = get_inputs()
    
    # Run original model
    with torch.no_grad():
        output_orig = model_orig(input_x_cpu.clone().cuda(), input_y_cpu.clone().cuda())
    
    # Run optimized model
    with torch.no_grad():
        output_new = model_new(input_x_cpu.clone(), input_y_cpu.clone()) # ModelNew moves inputs to GPU internally

    # Compare outputs
    tolerance = 1e-4
    if torch.allclose(output_orig, output_new, atol=tolerance, rtol=tolerance):
        print("Outputs from original and optimized models are close!")
        print(f"Max absolute difference: {torch.max(torch.abs(output_orig - output_new))}")
    else:
        print("Outputs from original and optimized models DIFFER!")
        print(f"Max absolute difference: {torch.max(torch.abs(output_orig - output_new))}")
        # print("Original output sample:", output_orig[0, :5])
        # print("New output sample:", output_new[0, :5])

    # Basic performance check (optional, for demonstration)
    print("\n--- Performance Check (simple timing) ---")
    num_runs = 100
    
    # Warm-up
    for _ in range(10):
        _ = model_orig(input_x_cpu.clone().cuda(), input_y_cpu.clone().cuda())
        _ = model_new(input_x_cpu.clone(), input_y_cpu.clone())
    
    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    # Time original model
    start_event.record()
    for _ in range(num_runs):
        _ = model_orig(input_x_cpu.clone().cuda(), input_y_cpu.clone().cuda())
    end_event.record()
    torch.cuda.synchronize()
    orig_time = start_event.elapsed_time(end_event) / num_runs
    print(f"Original Model average time: {orig_time:.4f} ms")

    # Time optimized model
    start_event.record()
    for _ in range(num_runs):
        _ = model_new(input_x_cpu.clone(), input_y_cpu.clone())
    end_event.record()
    torch.cuda.synchronize()
    new_time = start_event.elapsed_time(end_event) / num_runs
    print(f"Optimized Model average time: {new_time:.4f} ms")

    if orig_time > new_time:
        print(f"Optimized model is {orig_time / new_time:.2f}x faster!")
    else:
        print("Optimized model is not faster or is slower.")