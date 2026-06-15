import torch
from torch import nn
import torchvision

from PIL import Image


# use this code to load the model on cpu, if model is trained on gpu
# class Model(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.sequential = nn.Sequential(
#             nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5, stride=1, padding=2),
#             nn.MaxPool2d(2),

#             nn.Conv2d(in_channels=32, out_channels=32, kernel_size=5, stride=1, padding=2),
#             nn.MaxPool2d(2),

#             nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2),
#             nn.MaxPool2d(2),

#             nn.Flatten(),
#             nn.Linear(1024, 64),
#             nn.Linear(64, 10)
#         )

#     def forward(self,x ):
#         return self.sequential(x)
# model = torch.load("train_model.pth", map_location="cpu", weights_only=False)


# use this code to load the modelon cpu, if model is trained on cpu
model = torch.load("train_model.pth")
print(model)

image = Image.open("airplane.png")

resize = torchvision.transforms.Resize((32,32))
resize_img = resize(image)

tensor = torchvision.transforms.ToTensor()
tensor_img = tensor(resize_img)

reshape_img = torch.reshape(tensor_img, (1,3,32,32))

output = model(reshape_img)
print(output)
print(output.argmax(1))
