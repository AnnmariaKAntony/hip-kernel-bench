import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# CRITICAL RULE 1: Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code
fused_linear_relu_cpp_source = """
// CRITICAL RULE 2: Include hip_runtime.h for HIP API
#include <hip/hip_runtime.h>
#include <cstdio> // For fprintf and stderr if hipGetLastError is used for verbose error reporting

// Kernel for fused matrix multiplication (X @ W.T) + Bias + ReLU
// This kernel computes: Out[m, n] = ReLU(sum_k(X[m, k] * W[n, k]) + B[n])
// X: Input tensor, dimensions (M, K)
// W: Weight tensor, dimensions (N, K) - PyTorch's nn.Linear stores weights as (out_features, in_features)
// B: Bias tensor, dimensions (N)
// Out: Output tensor, dimensions (M, N)
__global__ void linear_relu_kernel(const float* x_ptr, const float* w_ptr, const float* b_ptr, float* out_ptr,
                                   int M, int K, int N) {
    // M = batch_size
    // K = input_features
    // N = output_features

    // Calculate global thread ID in a 2D grid
    int m = blockIdx.y * blockDim.y + threadIdx.y; // Row index for output (batch_size)
    int n = blockIdx.x * blockDim.x + threadIdx.x; // Column index for output (output_features)

    // Check bounds to ensure thread is within the output matrix
    if (m < M && n < N) {
        float sum = 0.0f;
        // Perform dot product for output element (m, n)
        // This computes the (m, n) element of X @ W.T
        // where X is (M, K) and W.T is (K, N).
        // Since W is stored as (N, K), W.T[k, n] is W[n, k].
        for (int k = 0; k < K; ++k) {
            sum += x_ptr[m * K + k] * w_ptr[n * K + k]; // x[m][k] * w[n][k]
        }

        // Add bias (broadcasted across the batch dimension)
        sum += b_ptr[n];

        // Apply ReLU activation: max(0, sum)
        out_ptr[m * N + n] = (sum > 0.0f) ? sum : 0.0f;
    }
}

// C++ wrapper function to launch the HIP kernel
torch::Tensor linear_relu_hip(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    w = w.contiguous();
    b = b.contiguous();

    // Get dimensions from the input tensors
    int M = x.size(0); // batch_size
    int K = x.size(1); // input_features
    int N = w.size(0); // output_features (number of output features for the linear layer)

    // Create the output tensor on the same device and with the same data type as input 'x'
    auto out = torch::zeros({M, N}, x.options());

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 32x32 threads (1024 threads per block) is a common optimization
    dim3 block_size(32, 32); 
    // Calculate grid dimensions to cover all elements (M rows, N columns)
    dim3 grid_size( (N + block_size.x - 1) / block_size.x, // Grid X for N columns
                    (M + block_size.y - 1) / block_size.y ); // Grid Y for M rows

    // CRITICAL RULE 3: Use the <<<blocks, threads>>> launch syntax
    linear_relu_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(), // Pointer to input data
        w.data_ptr<float>(), // Pointer to weight data
        b.data_ptr<float>(), // Pointer to bias data
        out.data_ptr<float>(), // Pointer to output data
        M, K, N
    );

    // Check for any HIP errors after kernel launch
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "HIP error in linear_relu_hip: %s\\n", hipGetErrorString(err));
        // In a production environment, you might want to throw a Python exception here.
    }

    return out;
}
"""

# CRITICAL RULE 4: Pass HIP source as cpp_sources
fused_linear_relu = load_inline(
    name="fused_linear_relu_extension",
    cpp_sources=fused_linear_relu_cpp_source,
    functions=["linear_relu_hip"],
    verbose=True, # Set to True for detailed compilation output
)

# CRITICAL RULE 5: Name your optimised model class ModelNew
class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_layer_sizes, output_size):
        """
        :param input_size: The number of input features
        :param hidden_layer_sizes: A list of ints containing the sizes of each hidden layer
        :param output_size: The number of output features
        """
        super(ModelNew, self).__init__()
        
        # Store the custom fused operation loaded from the HIP source
        self.fused_linear_relu_op = fused_linear_relu

        # ModuleList to hold the nn.Linear layers for the hidden layers
        # These layers will be fused with ReLU using our custom kernel
        self.linear_layers = nn.ModuleList()
        current_input_size = input_size
        
        for hidden_size in hidden_layer_sizes:
            # Create a standard nn.Linear layer. Its weights and biases will be used by the kernel.
            self.linear_layers.append(nn.Linear(current_input_size, hidden_size))
            current_input_size = hidden_size
        
        # The final layer is a standard nn.Linear without a subsequent ReLU activation
        self.final_linear = nn.Linear(current_input_size, output_size)
    
    def forward(self, x):
        """
        :param x: The input tensor, shape (batch_size, input_size)
        :return: The output tensor, shape (batch_size, output_size)
        """
        # Iterate through the hidden layers, applying the fused Linear + ReLU operation
        for linear_layer in self.linear_layers:
            # The weights and biases of the nn.Linear layer are automatically moved to the GPU
            # when the ModelNew instance is moved (e.g., model.to('cuda')).
            # We pass these parameters directly to our custom HIP function.
            x = self.fused_linear_relu_op.linear_relu_hip(x, linear_layer.weight, linear_layer.bias)
        
        # Apply the final linear layer using PyTorch's native implementation
        # This layer does not have a ReLU fused with it in the original architecture
        x = self.final_linear(x)
        return x