import torch
import torchvision
from torch.utils.tensorboard import SummaryWriter

dataset = torchvision.datasets.CIFAR10("./dataset", train=False, download=True, transform=torchvision.transforms.ToTensor())


class MySigmoid(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.sigmoid1 = torch.nn.Sigmoid()
    
    def forward(self, x):
        return self.sigmoid1(x)

dataloader = torch.utils.data.DataLoader(dataset, 64)

sigmoid1 = MySigmoid()

writer = SummaryWriter("output/writer")

step = 0
for data in dataloader:
    in_imgs, targets = data
    writer.add_images("sigmoid_in", in_imgs, step)

    out_imgs = sigmoid1(in_imgs)
    writer.add_images("sigmoid_out", out_imgs, step)

    step += 1

writer.close()
