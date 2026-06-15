import torchvision
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

compose = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])

train_dataset = torchvision.datasets.CIFAR10("dataset", train=True, transform=compose, download=True)
test_dataset = torchvision.datasets.CIFAR10("dataset", train=False, transform=compose, download=True)

dataloader = DataLoader(dataset=test_dataset, batch_size=64, shuffle=True)

writer = SummaryWriter("output/writer")
i = 0
for data in dataloader:
    imgs, target = data
    writer.add_images("dataloader", imgs, i)
    i += 1

writer.close()
