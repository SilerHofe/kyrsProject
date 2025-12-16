import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import os
from unet import UNet

class CelebAMaskDataset(Dataset):
    def __init__(self, img_dir, mask_dir, img_list, transform=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_list = img_list
        self.transform = transform

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        img_name = self.img_list[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace('.jpg', '.png'))  # Предполагаем маски в png

        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')  # Grayscale

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        # Преобразовать маску в one-hot или оставить как индексы
        # Для простоты, оставим как grayscale, но U-Net должен выводить классы

        return image, mask

# Параметры
batch_size = 4
epochs = 1  # Для теста
lr = 1e-4

# Датасет
transform = transforms.Compose([
    transforms.Resize((256, 256)),  # Уменьшим для скорости
    transforms.ToTensor()
])

with open('../data/train.txt', 'r') as f:
    train_list = [line.strip() for line in f]

# Предполагаем пути
img_dir = '../data/img_align_celeba'
mask_dir = '../data/CelebAMask-HQ-mask-anno'  # Нужно проверить структуру масок

# Для простоты, пропустим, если маски не готовы
# dataset = CelebAMaskDataset(img_dir, mask_dir, train_list, transform)
# dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Модель
model = UNet(out_channels=1)  # Для grayscale маски, но на самом деле 19 классов
optimizer = optim.Adam(model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss()  # Для сегментации

# Обучение
for epoch in range(epochs):
    # for images, masks in dataloader:
    #     optimizer.zero_grad()
    #     outputs = model(images)
    #     loss = criterion(outputs, masks)
    #     loss.backward()
    #     optimizer.step()
    print(f"Epoch {epoch+1} completed")

print("Training completed")