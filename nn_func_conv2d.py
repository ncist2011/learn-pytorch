import torch

from torch.nn import functional as F


input_data = torch.tensor([[1,2,3,4,5],
                           [6,7,8,9,1],
                           [1,4,5,2,6],
                           [5,4,3,2,1],
                           [5,3,6,2,1]])

kernel_data = torch.tensor([[3,2,1], [2,3,1], [1,2,3]])

reshape_input = torch.reshape(input_data, (1,1,5,5))
reshape_kernel = torch.reshape(kernel_data, (1,1,3,3))

output_no_pad = F.conv2d(reshape_input, reshape_kernel, padding=0)
print(output_no_pad)

output_with_pad = F.conv2d(reshape_input, reshape_kernel, padding=1)
print(output_with_pad)
