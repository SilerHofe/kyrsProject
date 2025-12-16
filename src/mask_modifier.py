import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskModifier(nn.Module):
    def __init__(self, mask_channels=19, text_dim=256, hidden_dim=128):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.mask_conv = nn.Conv2d(mask_channels, hidden_dim, 1)
        self.fusion = nn.Conv2d(hidden_dim * 2, hidden_dim, 3, padding=1)
        self.output = nn.Conv2d(hidden_dim, mask_channels, 1)

    def forward(self, mask, text_vec):
        # mask: (batch, 19, H, W)
        # text_vec: (batch, 256)
        batch, _, h, w = mask.shape

        # Проецируем текст
        text_feat = self.text_proj(text_vec)  # (batch, hidden_dim)
        text_feat = text_feat.unsqueeze(-1).unsqueeze(-1).expand(batch, -1, h, w)  # (batch, hidden_dim, H, W)

        # Конв маски
        mask_feat = self.mask_conv(mask)  # (batch, hidden_dim, H, W)

        # Сливаем
        combined = torch.cat([mask_feat, text_feat], dim=1)
        fused = F.relu(self.fusion(combined))
        modified_mask = self.output(fused)

        # Softmax по каналам для вероятностей классов
        modified_mask = F.softmax(modified_mask, dim=1)

        return modified_mask

if __name__ == "__main__":
    modifier = MaskModifier()
    mask = torch.randn(1, 19, 256, 256)
    text = torch.randn(1, 256)
    new_mask = modifier(mask, text)
    print(new_mask.shape)  # (1, 19, 256, 256)