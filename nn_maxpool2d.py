import torch
from torch import nn

input_data = torch.tensor([[1,2,3,4,5],
                           [6,7,8,9,1],
                           [1,4,5,2,6],
                           [5,4,3,2,1],
                           [5,3,6,2,1]])


reshape_input = torch.reshape(input_data, (-1,1,5,5))

class Maxpool2d(nn.Module):
    def __init__(self):
        super().__init__()
        self.maxpool2d = nn.MaxPool2d(3, ceil_mode=True)
    
    def forward(self, x):
        out = self.maxpool2d(x)
        return out

maxpool2d = Maxpool2d()

output = maxpool2d(reshape_input)
print(output)
