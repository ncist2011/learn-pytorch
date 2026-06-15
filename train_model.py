import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision

from model import Model


train_data = torchvision.datasets.CIFAR10("dataset", train=True, transform=torchvision.transforms.ToTensor(), download=True)

test_data = torchvision.datasets.CIFAR10("dataset", train=False, transform=torchvision.transforms.ToTensor(), download=True)


train_dataloader = DataLoader(train_data, batch_size=64)
test_dataloader = DataLoader(test_data, batch_size=64)

model = Model()
loss_fun = nn.CrossEntropyLoss()
learn_rate = 0.01
optim = torch.optim.SGD(model.parameters(), lr=learn_rate)

for epoc in range(30):
    for data in train_dataloader:
        imgs, targets = data
        out_imgs = model(imgs)
        loss = loss_fun(out_imgs, targets)

        optim.zero_grad()
        loss.backward()
        optim.step()

    total_corect = 0
    with torch.no_grad():
        for data in test_dataloader:
            imgs, targets = data
            out_imgs = model(imgs)
            current_corect = (out_imgs.argmax(1) == targets).sum()
            total_corect += current_corect
    print("test num {}, correct rate {}".format(epoc+1, total_corect/len(test_data)))

torch.save(model, "train_model.pth")
