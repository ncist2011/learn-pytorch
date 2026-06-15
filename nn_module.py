import torch
from torch import nn

class MyModule(nn.Module):
    def __init__(self):
        super(MyModule, self).__init__()

    def forward(self, x):
        x += 1
        return x


nn_module = MyModule()

input_data = torch.tensor(1)
print(input_data)
output_data = nn_module(input_data)
print(output_data)
