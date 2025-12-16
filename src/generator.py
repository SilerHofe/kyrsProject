import torch
import torch.nn as nn
import torch.nn.functional as F

# Упрощенный генератор на основе StyleGAN2 идей, но простой для реализации
class Generator(nn.Module):
    def __init__(self, mask_channels=19, text_dim=256, latent_dim=512, out_channels=3):
        super(Generator, self).__init__()
        self.mask_channels = mask_channels
        self.text_dim = text_dim

        # Mapping network (упрощенный)
        self.mapping = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 512)
        )

        # Synthesis network (упрощенный)
        self.conv1 = nn.Conv2d(mask_channels + text_dim, 512, 3, padding=1)
        self.conv2 = nn.Conv2d(512, 256, 3, padding=1)
        self.conv3 = nn.Conv2d(256, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, out_channels, 3, padding=1)

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

    def forward(self, mask, text_vec, noise=None):
        # mask: (batch, 19, H, W)
        # text_vec: (batch, 256)
        batch, _, h, w = mask.shape

        # Расширить text_vec до (batch, 256, H, W)
        text_expanded = text_vec.unsqueeze(-1).unsqueeze(-1).expand(batch, self.text_dim, h, w)

        # Конкатенировать маску и текст
        x = torch.cat([mask, text_expanded], dim=1)  # (batch, 19+256, H, W)

        # Генерация
        x = F.relu(self.conv1(x))
        x = self.up(x)
        x = F.relu(self.conv2(x))
        x = self.up(x)
        x = F.relu(self.conv3(x))
        x = self.up(x)
        x = torch.tanh(self.conv4(x))  # Выход в [-1,1]

        return x

if __name__ == "__main__":
    gen = Generator()
    mask = torch.randn(1, 19, 128, 128)  # Предполагаем вход 128x128
    text = torch.randn(1, 256)
    out = gen(mask, text)
    print(out.shape)  # (1, 3, 512, 512)