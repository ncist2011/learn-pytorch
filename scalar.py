from torch.utils.tensorboard import SummaryWriter


writer = SummaryWriter("output/writer")

for i in range(10):
    writer.add_scalar("y=x", i, i)

for j in range(10):
    writer.add_scalar("y=3x", 3 * j, j)

writer.close()
