import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
import torchvision

from torch.utils.data import DataLoader


dataset = torchvision.datasets.CIFAR10("dataset", train=False, transform=torchvision.transforms.ToTensor(), download=True)

dataloader = DataLoader(dataset, batch_size=64)

class Sequential(nn.Module):
    def __init__(self):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Conv2d(3, 32, 5, padding=2)
        )

    def forward(self, x):
        return self.sequential(x)

writer = SummaryWriter("output/writer")

sequential = Sequential()
i = 0
for data in dataloader:
    imgs, targets = data
    print(imgs.shape)
    seq_imgs = sequential(imgs)
    print(seq_imgs.shape)

