import numpy as np
from skimage import io, transform
import gc
import os
import torch
import torch.nn.functional as F
from torchvision import transforms
import pandas as pd
import subprocess
import time
from pathlib import Path
project_root = Path(__file__).resolve().parent

'''
Image related stuff
'''

def preprocessing_despeckler(img, downsample_scale=1.0, slice_idx = 0, n_slices = 1, multiple=16):
    """
    Preprocessing pipeline for despeckler network
    """
    img = normalise_img(img)
    img = slice_img(img, slice_idx = slice_idx, n_slices = n_slices)
    img = downsample(img, downsample_factor = downsample_scale, multiple = multiple)
    return img


def normalise_img(img, img_out_range = [0,1]): 
    """
    Normalisation of images to be usable for torch
    """
    img_out = (img-img.min())/(img.max()-img.min())*(img_out_range[1] - img_out_range[0]) + img_out_range[0]
    
    return img_out.astype(np.float32)


def downsample(img, downsample_factor=1.0, multiple=16): 
    if downsample_factor == 1.0:
        return crop_to_multiple(img, multiple)
    H, W = img.shape[:2]
    target_H = int(round(H / downsample_factor))
    target_W = int(round(W / downsample_factor))
    img_ds = transform.resize(
        img,
        (target_H, target_W),
        order=1,
        anti_aliasing=True,
        preserve_range=True,
    ).astype(np.float32)
    return crop_to_multiple(img_ds, multiple)


def crop_to_multiple(img: np.ndarray, multiple: int = 16) -> np.ndarray: 
    """
    Center-crops img so both spatial dimensions are multiples of `multiple`.
    img: shape (H, W) — single-channel float32
    """
    H, W = img.shape
    new_H = (H // multiple) * multiple
    new_W = (W // multiple) * multiple

    top  = (H - new_H) // 2
    left = (W - new_W) // 2
    return img[top : top + new_H, left : left + new_W]

def slice_img(img: np.ndarray, slice_idx: int, n_slices: int) -> np.ndarray: 
    """
    Slices a [H, W] numpy image along the W dimension.
    Returns the slice at slice_idx out of n_slices equal parts.
    """
    W       = img.shape[1]
    slice_w = W // n_slices
    x_start = slice_idx * slice_w
    x_end   = x_start + slice_w
    return img[:, x_start:x_end]

def image_similarity(img01, img02, option = 'diff'):#y
    from skimage.util import compare_images
    from skimage.metrics import structural_similarity as ssim
    if option == 'diff':
        diff_norm_min = min(img01.min(),img02.min())
        diff_norm_max = max(img01.max(),img02.max())
        sim_map = ((1 - compare_images(img01, img02, method='diff')) - diff_norm_min)/(diff_norm_max - diff_norm_min)   
    elif option == 'ssim':
        mssim, sim_map = ssim(img01, img02, full = True, data_range = 1.0)
        return sim_map, 1 - mssim
    penalty = np.sum((1 - sim_map**2))/sim_map.shape[0]/sim_map.shape[1]

    return sim_map, penalty

def check_outdir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
        print(f"Creating out_dir {dir_path}")
        return 0  


def warp_image(img, displacement):
    """
    Warps img using a displacement field.

    img:          [B, 1, H, W]  — distorted input image
    displacement: [B, 2, H, W]  — predicted (Δx, Δy) in pixel units
    returns:      [B, 1, H, W]  — corrected image
    """
    B, _, H, W = img.shape

    # Build normalised base grid in [-1, 1] (PyTorch convention)
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1, 1, H, device=img.device),
        torch.linspace(-1, 1, W, device=img.device),
        indexing='ij'
    )
    base_grid = torch.stack([grid_x, grid_y], dim=-1)   # [H, W, 2]
    base_grid = base_grid.unsqueeze(0).expand(B, -1, -1, -1)  # [B, H, W, 2]

    # Normalise displacement from pixel units to [-1, 1] units
    norm = torch.tensor([2.0 / (W - 1), 2.0 / (H - 1)],
                        device=img.device).view(1, 1, 1, 2)
    disp_norm = displacement.permute(0, 2, 3, 1) * norm  # [B, H, W, 2]

    # Add displacement to base grid and sample
    sample_grid = base_grid + disp_norm
    img_warped = F.grid_sample(img, sample_grid,
                           mode='bilinear',
                           padding_mode='border',
                           align_corners=True)
    return img_warped

# ---------------------------------------------------------------------------
# SSIM implementation in torch + helpers
# ---------------------------------------------------------------------------

def _gaussian_kernel(window_size: int, sigma: float, channels: int) -> torch.Tensor:
    """1-D Gaussian → outer product → repeated for every channel."""
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    kernel_2d = g.unsqueeze(1) @ g.unsqueeze(0)           # (W, W)
    kernel_4d = kernel_2d.unsqueeze(0).unsqueeze(0)        # (1, 1, W, W)
    return kernel_4d.expand(channels, 1, window_size, window_size).contiguous()


def _apply_gaussian(x: torch.Tensor, kernel: torch.Tensor, window_size: int) -> torch.Tensor:
    """Depthwise Gaussian blur — identical to skimage's uniform_filter approach."""
    channels = x.shape[1]
    pad = window_size // 2
    return F.conv2d(x, kernel, padding=pad, groups=channels)


def ssim_torch( 
    img1: torch.Tensor,
    img2: torch.Tensor,
    *,
    data_range: float = 1.0,
    window_size: int = 7,
    sigma: float = 1.5,
    K1: float = 0.01,
    K2: float = 0.03,
    return_map: bool = False,
) -> torch.Tensor:
    """
    Structural Similarity Index (SSIM) — differentiable PyTorch implementation.

    Matches skimage defaults (window_size=7, sigma=1.5, gaussian_weights=True).

    Parameters
    ----------
    img1, img2 : Tensor  shape (B, C, H, W), float32
    data_range : float   max pixel value (1.0 for [0,1], 255 for uint8)
    window_size: int     size of the Gaussian window (skimage default: 7)
    sigma      : float   std-dev of the Gaussian (skimage default: 1.5)
    K1, K2     : float   stability constants (skimage defaults)
    return_map : bool    if True also return the per-pixel SSIM map

    Returns
    -------
    score : Tensor  scalar mean SSIM in [-1, 1]  (optionally also map)
    """
    if img1.shape != img2.shape:
        raise ValueError(f"img1 and img2 must have the same shape, got {img1.shape} vs {img2.shape}")
    if img1.dim() != 4:
        raise ValueError("Inputs must be 4-D tensors (B, C, H, W)")

    channels = img1.shape[1]
    kernel = _gaussian_kernel(window_size, sigma, channels).to(img1.device, img1.dtype)

    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    mu1 = _apply_gaussian(img1, kernel, window_size)
    mu2 = _apply_gaussian(img2, kernel, window_size)

    mu1_sq  = mu1 * mu1
    mu2_sq  = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = _apply_gaussian(img1 * img1, kernel, window_size) - mu1_sq
    sigma2_sq = _apply_gaussian(img2 * img2, kernel, window_size) - mu2_sq
    sigma12   = _apply_gaussian(img1 * img2, kernel, window_size) - mu1_mu2

    numerator   = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

    ssim_map = numerator / denominator          # (B, C, H, W)
    score    = ssim_map.mean()

    if return_map:
        return score, ssim_map
    return score



'''
NN related stuff
'''

def img_to_tensor(fullfile_img2read):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img = io.imread(fullfile_img2read)  # shape: [H, W]
    img_tensor = normalise_img(img)          
    img_tensor = transforms.ToTensor()(img_tensor).unsqueeze(0).to(device)  # [1, 1, H, W]

    return img_tensor


def inference_from_image(img, meta, hparams, model):

    img_raw_np = preprocessing_despeckler(img,hparams['downsample_scale']) 

    meta_test = torch.tensor(meta, dtype=torch.float32)
    meta_mean   = torch.tensor(hparams['meta_mean'], dtype=torch.float32)
    meta_std    = torch.tensor(hparams['meta_std'],  dtype=torch.float32)
    meta_normed = (meta_test - meta_mean) / meta_std 

    img_raw_t   = torch.from_numpy(img_raw_np).unsqueeze(0).unsqueeze(0).to(hparams['device'])  # [1, 1, H, W]
    meta_tensor = meta_normed   
    meta_t  = meta_tensor.unsqueeze(0).to(hparams['device'])                            # [1, z_dim]

    model.eval()
    with torch.no_grad():
        displacement = model(img_raw_t, z_film = meta_t)          # [1, 2, H, W]
        img_warped   = warp_image(img_raw_t, displacement)      # [1, 1, H, W]

    dx       = displacement[0, 0].cpu().numpy()
    dy       = displacement[0, 1].cpu().numpy()

    return img_warped[0, 0].cpu().numpy(), dx, dy


def inference_from_path(img_path, hparams, model):
    if Path(hparams['df_path']).exists():
        df = pd.read_csv(hparams['df_path'])
    else:
        alt_df_path = project_root / str(hparams['df_path']).split("despeckler/")[-1]
        # print(f"Reading alternative df path: {alt_df_path}")
        df = pd.read_csv(alt_df_path)
        df["image_path"] = df["image_path"].apply(lambda p: project_root.parent / Path(*Path(p).parts[-6:]))
        

    if len(df[df['image_path'].astype(str) == str(img_path)]) == 1:
        df_tmp = df[df['image_path'].astype(str) == str(img_path)]
    else:
        df_tmp = df[df['image_path'].astype(str) == str(hparams['viz_img_path'])]
    
    img_raw_np = preprocessing_despeckler(io.imread(df_tmp['image_path'].values[0]),hparams['downsample_scale']) 

    meta_test = torch.tensor(df_tmp[hparams['meta_cols']].values[0], dtype=torch.float32)
    meta_mean   = torch.tensor(hparams['meta_mean'], dtype=torch.float32)
    meta_std    = torch.tensor(hparams['meta_std'],  dtype=torch.float32)
    meta_normed = (meta_test - meta_mean) / meta_std 

    img_raw_t   = torch.from_numpy(img_raw_np).unsqueeze(0).unsqueeze(0).to(hparams['device'])  # [1, 1, H, W]
    meta_tensor = meta_normed   
    meta_t  = meta_tensor.unsqueeze(0).to(hparams['device'])                            # [1, z_dim]

    model.eval()
    with torch.no_grad():
        displacement = model(img_raw_t, z_film = meta_t)          # [1, 2, H, W]
        img_warped   = warp_image(img_raw_t, displacement)      # [1, 1, H, W]

    dx       = displacement[0, 0].cpu().numpy()
    dy       = displacement[0, 1].cpu().numpy()

    return img_warped[0, 0].cpu().numpy(), dx, dy

def get_gpu_temp():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    return int(result.stdout.strip().split("\n")[0])

def gpu_cooling(T_high = 82, T_low = 75, dt_wait = 5):
    dt_wait_tot = 0
    if get_gpu_temp() >= T_high:
        while get_gpu_temp() >= T_low:
            # print(f"\nHit {T_high}°C limit! GPU temp now {get_gpu_temp()}°C Cooling down... (waiting for temp <= {T_low}°C) | total wait: {dt_wait_tot}s", end="\r")
            dt_wait_tot += dt_wait
            time.sleep(dt_wait)
    return dt_wait_tot