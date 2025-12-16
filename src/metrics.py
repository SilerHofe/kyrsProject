import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import inception_v3
import numpy as np
from scipy.linalg import sqrtm
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt

def calculate_fid(real_images, gen_images, device='cpu'):
    """
    Calculate Fréchet Inception Distance
    real_images, gen_images: list of tensors (C, H, W)
    """
    inception = inception_v3(pretrained=True, transform_input=False).to(device)
    inception.eval()
    inception.fc = torch.nn.Identity()  # Remove classifier

    def get_features(images):
        features = []
        with torch.no_grad():
            for img in images:
                img = F.interpolate(img.unsqueeze(0), size=(299, 299), mode='bilinear', align_corners=False)
                feat = inception(img.to(device))
                features.append(feat.cpu().numpy())
        return np.concatenate(features, axis=0)

    real_feat = get_features(real_images)
    gen_feat = get_features(gen_images)

    mu_real = np.mean(real_feat, axis=0)
    sigma_real = np.cov(real_feat, rowvar=False)
    mu_gen = np.mean(gen_feat, axis=0)
    sigma_gen = np.cov(gen_feat, rowvar=False)

    diff = mu_real - mu_gen
    covmean = sqrtm(sigma_real.dot(sigma_gen))
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(sigma_real + sigma_gen - 2 * covmean)
    return fid

def calculate_is(gen_images, device='cpu'):
    """
    Calculate Inception Score
    gen_images: list of tensors (C, H, W)
    """
    inception = inception_v3(pretrained=True, transform_input=False).to(device)
    inception.eval()

    def get_preds(images):
        preds = []
        with torch.no_grad():
            for img in images:
                img = F.interpolate(img.unsqueeze(0), size=(299, 299), mode='bilinear', align_corners=False)
                pred = F.softmax(inception(img.to(device)), dim=1)
                preds.append(pred.cpu().numpy())
        return np.concatenate(preds, axis=0)

    preds = get_preds(gen_images)
    py = np.mean(preds, axis=0)
    kl_div = preds * (np.log(preds + 1e-16) - np.log(py + 1e-16))
    is_score = np.exp(np.mean(np.sum(kl_div, axis=1)))
    return is_score

def calculate_ssim(real_images, gen_images):
    """
    Calculate average SSIM (SOA as Structural Similarity)
    """
    ssim_scores = []
    for real, gen in zip(real_images, gen_images):
        real_np = real.permute(1, 2, 0).numpy()
        gen_np = gen.permute(1, 2, 0).numpy()
        score = ssim(real_np, gen_np, multichannel=True, data_range=1.0)
        ssim_scores.append(score)
    return np.mean(ssim_scores)

def plot_comparison(methods, fid_scores, is_scores, ssim_scores):
    """
    Plot comparison graphs
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].bar(methods, fid_scores, color='blue')
    axes[0].set_title('FID Scores')
    axes[0].set_ylabel('FID')

    axes[1].bar(methods, is_scores, color='green')
    axes[1].set_title('Inception Scores')
    axes[1].set_ylabel('IS')

    axes[2].bar(methods, ssim_scores, color='red')
    axes[2].set_title('SSIM Scores')
    axes[2].set_ylabel('SSIM')

    plt.tight_layout()
    plt.savefig('../result/comparison_graphs.png')
    plt.show()

if __name__ == "__main__":
    # Example
    real = [torch.rand(3, 256, 256) for _ in range(10)]
    gen = [torch.rand(3, 256, 256) for _ in range(10)]
    fid = calculate_fid(real, gen)
    is_score = calculate_is(gen)
    ssim_score = calculate_ssim(real, gen)
    print(f"FID: {fid}, IS: {is_score}, SSIM: {ssim_score}")

    # Plot
    methods = ['Method1', 'Method2']
    fids = [fid, fid + 10]
    iss = [is_score, is_score - 1]
    ssims = [ssim_score, ssim_score - 0.1]
    plot_comparison(methods, fids, iss, ssims)