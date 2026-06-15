from PIL import Image
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter


image_path = '2.png'

pil_img = Image.open(image_path)

resize = transforms.Resize((1024))
resize_img = resize(pil_img)

tensor = transforms.ToTensor()

tensor_img = tensor(resize_img)

writer = SummaryWriter("output/writer")
writer.add_image("resize", tensor_img, 1)
