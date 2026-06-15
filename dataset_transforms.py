import torchvision
from torchvision import transforms

from torch.utils.tensorboard import SummaryWriter

compose = transforms.Compose([transforms.ToTensor()])

train_set = torchvision.datasets.CIFAR10("dataset", train=True, transform=compose, download=True)
test_set = torchvision.datasets.CIFAR10("dataset", train=False, transform=compose, download=True)

writer = SummaryWriter("output/writer")

i = 0
for train_img in train_set:
    img, target = train_img
    writer.add_image("cifar10dataset", img, i)
    i += 1

writer.close()
