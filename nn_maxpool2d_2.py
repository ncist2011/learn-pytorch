import torch
from torch import nn
import torchvision
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader


class Maxpool2d(nn.Module):
    def __init__(self):
        super().__init__()
        self.maxpool2d = nn.MaxPool2d(3, ceil_mode=True)
    
    def forward(self, x):
        out = self.maxpool2d(x)
        return out

dataset = torchvision.datasets.CIFAR10("dataset", train=False, transform=torchvision.transforms.ToTensor(), download=True)

dataloader = DataLoader(dataset, batch_size=64)
maxpool2d = Maxpool2d()

i = 0
writer = SummaryWriter("output/writer")
for data in dataloader:
    imgs, targets = data
    output_imgs = maxpool2d(imgs)

    writer.add_images("maxpool2d_imgs", output_imgs, i)
    i += 1

writer.close()

