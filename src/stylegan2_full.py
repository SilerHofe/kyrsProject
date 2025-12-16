import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MappingNetwork(nn.Module):
    def __init__(self, latent_dim=512, n_layers=8):
        super().__init__()
        layers = []
        for _ in range(n_layers):
            layers.append(nn.Linear(latent_dim, latent_dim))
            layers.append(nn.LeakyReLU(0.2))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)

class SynthesisBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.to_rgb = nn.Conv2d(out_channels, 3, 1)

    def forward(self, x, w):
        # Style modulation (упрощено)
        x = self.conv1(x)
        x = F.leaky_relu(x, 0.2)
        x = self.conv2(x)
        x = F.leaky_relu(x, 0.2)
        rgb = self.to_rgb(x)
        return x, rgb

class StyleGAN2Generator(nn.Module):
    def __init__(self, latent_dim=512, start_res=4, end_res=256):
        super().__init__()
        self.mapping = MappingNetwork(latent_dim)
        self.start_res = start_res
        self.end_res = end_res

        # Progressive blocks
        self.blocks = nn.ModuleList()
        in_ch = latent_dim
        for res in [4, 8, 16, 32, 64, 128, 256]:
            if res > end_res:
                break
            out_ch = min(latent_dim, in_ch // 2)
            self.blocks.append(SynthesisBlock(in_ch, out_ch))
            in_ch = out_ch

        self.to_rgb_final = nn.Conv2d(out_ch, 3, 1)

    def forward(self, z, alpha=1.0):
        w = self.mapping(z)
        x = torch.randn(z.shape[0], self.start_res**2 * 512, 1, 1).view(z.shape[0], 512, self.start_res, self.start_res)

        for i, block in enumerate(self.blocks):
            x, rgb = block(x, w)
            if i == len(self.blocks) - 1:
                rgb_final = self.to_rgb_final(x)
                break

        return torch.tanh(rgb_final)

if __name__ == "__main__":
    gen = StyleGAN2Generator()
    z = torch.randn(1, 512)
    img = gen(z)
    print(img.shape)  # (1, 3, 256, 256)