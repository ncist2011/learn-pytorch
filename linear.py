import torch
from torch import nn
import torchvision


dataset  = torchvision.datasets.CIFAR10("dataset", train=False, transform=torchvision.transforms.ToTensor(), download=True)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=64)

class Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(196608 , 10)

    def forward(self, x):
        return self.linear(x)

linear = Linear()
i = 0
for data in dataloader:
    imgs, targets = data
    imgs = torch.flatten(imgs)
    out = linear(imgs)
