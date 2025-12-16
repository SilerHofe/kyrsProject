import torch
import torch.nn.functional as F
import numpy as np

def alpha_matting(image, mask):
    """
    Простая реализация alpha matting без OpenCV.
    image: torch.Tensor (C, H, W) or (H, W, C)
    mask: torch.Tensor (H, W) - binary mask
    """
    # Предполагаем image (H, W, C), mask (H, W)
    if image.dim() == 3 and image.shape[0] == 3:
        image = image.permute(1, 2, 0)  # to HWC

    # Простой alpha matting: размываем маску с помощью torch и используем как alpha
    mask_np = mask.cpu().numpy().astype(np.float32)

    # Размываем маску с помощью гауссова blur (простая реализация)
    kernel_size = 15
    sigma = 2.0
    kernel = torch.exp(-torch.arange(-(kernel_size//2), kernel_size//2+1, dtype=torch.float32)**2 / (2*sigma**2))
    kernel = kernel / kernel.sum()
    kernel_2d = kernel[:, None] @ kernel[None, :]

    mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0)
    blurred_mask = F.conv2d(mask_tensor, kernel_2d.unsqueeze(0).unsqueeze(0), padding=kernel_size//2)
    alpha = blurred_mask.squeeze().numpy()

    # Применяем alpha
    image_np = image.cpu().numpy()
    foreground = image_np * alpha[:, :, np.newaxis]
    background = np.zeros_like(image_np)  # Предполагаем черный фон
    result = foreground + background * (1 - alpha[:, :, np.newaxis])

    # Добавляем alpha канал
    result_with_alpha = np.concatenate([result, (alpha * 255).astype(np.uint8)[:, :, np.newaxis]], axis=2)

    return result_with_alpha

# Пример использования
if __name__ == "__main__":
    import torch
    image = torch.rand(3, 256, 256)
    mask = torch.rand(256, 256) > 0.5
    result = alpha_matting(image, mask.float())
    print(result.shape)  # (256, 256, 4)