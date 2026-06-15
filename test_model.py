import torch
import torchvision

from PIL import Image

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
