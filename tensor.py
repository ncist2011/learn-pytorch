from PIL import Image
from torch.utils.tensorboard import SummaryWriter

from torchvision import transforms

writer = SummaryWriter("output/writer")

image_path = "1.png"
pil_img = Image.open(image_path)

totensor = transforms.ToTensor()
# pil_image is PIL image, convert it to tensor img
tensor_img  = totensor(pil_img)

# add_image need tensor type or numpy type
writer.add_image("testipilimage", tensor_img, 1)
writer.close()
