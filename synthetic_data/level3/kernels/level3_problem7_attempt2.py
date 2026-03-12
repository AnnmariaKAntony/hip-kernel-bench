import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

os.environ["CXX"] = "hipcc"

concatenate_channels_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio>
#include <torch/extension.h>

__global__ void concatenate_channels_kernel(
    const float* branch1x1_ptr, int C1,
    const float* branch3x3_ptr, int C2,
    const float* branch5x5_ptr, int C3,
    const float* branch_pool_ptr, int C4,
    float* out_ptr,
    int B, int H, int W, int total_C) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = B * total_C * H * W;

    if (idx < total_elements_out) {
        int w_out = idx % W;
        int h_out = (idx / W) % H;
        int c_out = (idx / (W * H)) % total_C;
        int b_out = idx / (total_C * H * W);

        int spatial_stride = H * W;

        if (c_out < C1) {
            int c_in = c_out;
            int input_idx = b_out * C1 * spatial_stride + c_in * spatial_stride + h_out * W + w_out;
            out_ptr[idx] = branch1x1_ptr[input_idx];
        } else if (c_out < C1 + C2) {
            int c_in = c_out - C1;
            int input_idx = b_out * C2 * spatial_stride + c_in * spatial_stride + h_out * W + w_out;
            out_ptr[idx] = branch3x3_ptr[input_idx];
        } else if (c_out < C1 + C2 + C3) {
            int c_in = c_out - (C1 + C2);
            int input_idx = b_out * C3 * spatial_stride + c_in * spatial_stride + h_out * W + w_out;
            out_ptr[idx] = branch5x5_ptr[input_idx];
        } else {
            int c_in = c_out - (C1 + C2 + C3);
            int input_idx = b_out * C4 * spatial_stride + c_in * spatial_stride + h_out * W + w_out;
            out_ptr[idx] = branch_pool_ptr[input_idx];
        }
    }
}

torch::Tensor concatenate_channels_hip(
    torch::Tensor branch1x1,
    torch::Tensor branch3x3,
    torch::Tensor branch5x5,
    torch::Tensor branch_pool) {

    branch1x1 = branch1x1.contiguous();
    branch3x3 = branch3x3.contiguous();
    branch5x5 = branch5x5.contiguous();
    branch_pool = branch_pool.contiguous();

    int B = branch1x1.size(0);
    int C1 = branch1x1.size(1);
    int H = branch1x1.size(2);
    int W = branch1x1.size(3);

    int C2 = branch3x3.size(1);
    int C3 = branch5x5.size(1);
    int C4 = branch_pool.size(1);

    int total_C = C1 + C2 + C3 + C4;

    auto out = torch::zeros({B, total_C, H, W}, branch1x1.options());

    int total_elements = B * total_C * H * W;
    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    concatenate_channels_kernel<<<num_blocks, block_size>>>(
        branch1x1.data_ptr<float>(), C1,
        branch3x3.data_ptr<float>(), C2,
        branch5x5.data_ptr<float>(), C3,
        branch_pool.data_ptr<float>(), C4,
        out.data_ptr<float>(),
        B, H, W, total_C
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "HIP error in concatenate_channels_hip: %s\\n", hipGetErrorString(err));
        AT_ERROR("HIP kernel launch failed: %s", hipGetErrorString(err));
    }

    return out;
}
"""

fused_cat_channels = load_inline(
    name="concatenate_channels_extension",
    cpp_sources=[concatenate_channels_cpp_source],
    functions=["concatenate_channels_hip"],
    verbose=True,
)

class InceptionModuleNew(nn.Module):
    def __init__(self, in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj):
        super(InceptionModuleNew, self).__init__()
        
        self.branch1x1 = nn.Conv2d(in_channels, out_1x1, kernel_size=1)
        
        self.branch3x3 = nn.Sequential(
            nn.Conv2d(in_channels, reduce_3x3, kernel_size=1),
            nn.Conv2d(reduce_3x3, out_3x3, kernel_size=3, padding=1)
        )
        
        self.branch5x5 = nn.Sequential(
            nn.Conv2d(in_channels, reduce_5x5, kernel_size=1),
            nn.Conv2d(reduce_5x5, out_5x5, kernel_size=5, padding=2)
        )
        
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1)
        )
    
    def forward(self, x):
        branch1x1 = self.branch1x1(x)
        branch3x3 = self.branch3x3(x)
        branch5x5 = self.branch5x5(x)
        branch_pool = self.branch_pool(x)
        
        return fused_cat_channels.concatenate_channels_hip(branch1x1, branch3x3, branch5x5, branch_pool)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.maxpool1 = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=1)
        self.conv3 = nn.Conv2d(64, 192, kernel_size=3, padding=1)
        self.maxpool2 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.inception3a = InceptionModuleNew(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = InceptionModuleNew(256, 128, 128, 192, 32, 96, 64)
        self.maxpool3 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.inception4a = InceptionModuleNew(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = InceptionModuleNew(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = InceptionModuleNew(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = InceptionModuleNew(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = InceptionModuleNew(528, 256, 160, 320, 32, 128, 128)
        self.maxpool4 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.inception5a = InceptionModuleNew(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = InceptionModuleNew(832, 384, 192, 384, 48, 128, 128)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.0)
        self.fc = nn.Linear(1024, num_classes)
    
    def forward(self, x):
        x = self.maxpool1(F.relu(self.conv1(x)))
        x = F.relu(self.conv2(x))
        x = self.maxpool2(F.relu(self.conv3(x)))
        
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.maxpool3(x)
        
        x = self.inception4a(x)
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        x = self.inception4e(x)
        x = self.maxpool4(x)
        
        x = self.inception5a(x)
        x = self.inception5b(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        
        return x