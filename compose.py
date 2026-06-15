from torch.utils.tensorboard import SummaryWriter
from PIL import Image
from torchvision import transforms


image_path = '2.png'
pil_img = Image.open(image_path)

resize = transforms.Resize((2048,2048))
tensor = transforms.ToTensor()

compose = transforms.Compose([resize, tensor])

compose_img = compose(pil_img)

writer = SummaryWriter("output/writer")
writer.add_image("compose", compose_img, 1)

writer.close()
