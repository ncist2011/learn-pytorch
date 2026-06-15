import torch
from torch import nn


input = torch.tensor([[1,-1],
                      [2, -2]])

output = torch.reshape(input, (-1,1,2,2))

class ReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x)

relu = ReLU()

out = relu(output)
print(out)
