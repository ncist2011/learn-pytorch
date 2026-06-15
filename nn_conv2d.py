import torch
from torch import nn
import torchvision
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader


test_set = torchvision.datasets.CIFAR10("dataset", train=False, transform=torchvision.transforms.ToTensor(), download=True)

dataloader = DataLoader(dataset=test_set, batch_size=64, shuffle=True)

class TestNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=3, stride=1, padding=0)

    def forward(self, x):
        x = self.conv2d(x)
        return x

test_conv2d = TestNN()

writer = SummaryWriter("output/writer")

i = 0
for data in dataloader:
    imgs, targets = data
    print(targets)
    writer.add_images("test_conv2d_in", imgs, i)

    out_imgs = test_conv2d(imgs)
    reshape_out = torch.reshape(out_imgs, (-1, 3, 30, 30))
    writer.add_images("test_conv2d_out", reshape_out, i)

    i += 1

writer.close()
