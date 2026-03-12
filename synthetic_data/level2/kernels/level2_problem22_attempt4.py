import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline # CRITICAL FIX: Import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

hip_kernel_source = """
#include <hip/hip_runtime.h> // CRITICAL RULE 2: Include hip_runtime.h
#include <torch/extension.h> // For torch::Tensor and other PyTorch C++ APIs
#include <cmath>             // For tanhf, expf, logf
#include <algorithm>         // For fmaxf, fminf for clamp

// Fused kernel for scalar multiplication, self-addition (doubling), and clamping.
// Operates element-wise on the input tensor.
__global__ void fused_scale_double_clamp_kernel(const float* input, float* output,
                                                float scale_factor, float clamp_min,
                                                float clamp_max, int total_elements) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // 1. x = x * self.scale_factor
        val = val * scale_factor;
        
        // 2. x = x + x (equivalent to x * 2.0f)
        val = val * 2.0f;
        
        // 3. x = torch.clamp(x, self.clamp_min, self.clamp_max)
        val = fmaxf(clamp_min, fminf(clamp_max, val)); 
        
        output[idx] = val;
    }
}

// Device function for Mish activation: x * tanh(softplus(x)) where softplus(x) = log(1 + exp(x))
__device__ float mish_activation_device(float x) {
    // softplus(x) = log(1.0f + expf(x))
    float softplus_x = logf(1.0f + expf(x));
    // Mish(x) = x * tanhf(softplus(x))
    return x * tanhf(softplus_x);
}

// Fused kernel for element-wise multiplication of input by its Mish activation.
// Operates on a (batch_size, 1) tensor.
__global__ void fused_mish_mul_self_kernel(const float* input, float* output,
                                           int total_elements) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // CRITICAL RULE 3: <<<blocks, threads>>> launch syntax

    if (idx < total_elements) {
        float val = input[idx];
        
        // x = x * torch.nn.functional.mish(x)
        val = val * mish_activation_device(val);
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the fused_scale_double_clamp_kernel
torch::Tensor fused_scale_double_clamp_hip(torch::Tensor input, float scale_factor,
                                            float clamp_min, float clamp_max) {
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");

    int total_elements = input.numel();
    torch::Tensor output = torch::empty_like(input);

    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    fused_scale_double_clamp_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        scale_factor, clamp_min, clamp_max, total_elements
    );
    return output;
}

// PyTorch wrapper function that launches the fused_mish_mul_self_kernel
torch::Tensor fused_mish_mul_self_hip(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 2 && input.size(1) == 1, "Input tensor for this kernel must be (N, 1)");

    int total_elements = input.numel(); // This will be batch_size
    torch::Tensor output = torch::empty_like(input);

    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    fused_mish_mul_self_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), total_elements
    );
    return output;
}
"""

# Load the HIP kernels using torch.utils.cpp_extension.load_inline
# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_ops = load_inline(
    name="fused_ops_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_scale_double_clamp_hip", "fused_mish_mul_self_hip"],
    verbose=False, # Set to True for detailed compilation output, useful for debugging
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication, then a fused
    scale-double-clamp operation, followed by LogSumExp, and finally a fused
    Mish-multiply-self activation using custom HIP kernels for improved performance on AMD GPUs.
    """
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.matmul = nn.Linear(input_size, hidden_size).cuda()
        
        # Store scalar parameters to pass to the fused kernels
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        
        # Store references to the fused HIP kernel functions
        self.fused_scale_double_clamp = fused_ops.fused_scale_double_clamp_hip
        self.fused_mish_mul_self = fused_ops.fused_mish_mul_self_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Matrix multiplication
        x = self.matmul(x) # (batch_size, hidden_size)

        # 2. Fused scalar multiplication, self-addition, and clamping
        x = self.fused_scale_double_clamp(x, self.scale_factor, self.clamp_min, self.clamp_max) # (batch_size, hidden_size)

        # 3. LogSumExp (using PyTorch's optimized implementation)
        x = torch.logsumexp(x, dim=1, keepdim=True) # (batch_size, 1)

        # 4. Fused Mish activation and multiplication by self
        x = self.fused_mish_mul_self(x) # (batch_size, 1)
        
        return x

# Example usage (for testing purposes, not part of the required output)
if __name__ == '__main__':
    batch_size = 1024
    input_size = 8192
    hidden_size = 8192
    scale_factor = 2.0
    clamp_min = -10.0
    clamp_max = 10.0

    # Original PyTorch Model (for comparison)
    class Model(nn.Module):
        def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
            super(Model, self).__init__()
            self.matmul = nn.Linear(input_size, hidden_size)
            self.scale_factor = scale_factor
            self.clamp_min = clamp_min
            self.clamp_max = clamp_max

        def forward(self, x):
            x = self.matmul(x)
            x = x * self.scale_factor
            x = x + x
            x = torch.clamp(x, self.clamp_min, self.clamp_max)
            x = torch.logsumexp(x, dim=1, keepdim=True)
            x = x * torch.nn.functional.mish(x)
            return x

    # Instantiate models
    model_orig = Model(input_size, hidden_size, scale_factor, clamp_min, clamp_max).cuda()
    model_new = ModelNew(input_size, hidden_size, scale_factor, clamp_min, clamp_max)

    # Copy weights from original model to new model's linear layer
    model_new.matmul.weight.data.copy_(model_orig.matmul.weight.data)
    if model_orig.matmul.bias is not None:
        model_new.matmul.bias.data.copy_(model_orig.matmul.bias.data)

    # Create input tensor
    x_cpu = torch.rand(batch_size, input_size)
    x_gpu = x_cpu.cuda()

    # Forward pass with original model
    output_orig = model_orig(x_gpu)

    # Forward pass with new model
    output_new = model_new(x_gpu)

    # Compare outputs
    print("Original output shape:", output_orig.shape)
    print("New output shape:", output_new.shape)
    print("Original output (first 5 elements):\n", output_orig[:5].cpu())
    print("New output (first 5 elements):\n", output_new[:5].cpu())

    # Check for numerical equivalence
    tolerance = 1e-4
    if torch.allclose(output_orig, output_new, atol=tolerance, rtol=tolerance):
        print("\nOutputs are numerically close!")
    else:
        print("\nWARNING: Outputs differ significantly!")
        diff = torch.abs(output_orig - output_new)
        print("Max absolute difference:", diff.max().item())
        print("Mean absolute difference:", diff.mean().item())

    # Basic performance check (not rigorous benchmarking)
    print("\nBenchmarking (simple forward pass):")
    num_runs = 100
    
    # Original model
    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    for _ in range(num_runs):
        _ = model_orig(x_gpu)
    end_event.record()
    torch.cuda.synchronize()
    orig_time_ms = start_event.elapsed_time(end_event) / num_runs
    print(f"Original model average time: {orig_time_ms:.4f} ms")

    # New model
    torch.cuda.synchronize()
    start_event.record()
    for _ in range(num_runs):
        _ = model_new(x_gpu)
    end_event.record()
    torch.cuda.synchronize()
    new_time_ms = start_event.elapsed_time(end_event) / num_runs
    print(f"New model average time: {new_time_ms:.4f} ms")

    if new_time_ms < orig_time_ms:
        print(f"New model is faster by {(orig_time_ms - new_time_ms) / orig_time_ms * 100:.2f}%")
    else:
        print(f"New model is slower by {(new_time_ms - orig_time_ms) / orig_time_ms * 100:.2f}%")