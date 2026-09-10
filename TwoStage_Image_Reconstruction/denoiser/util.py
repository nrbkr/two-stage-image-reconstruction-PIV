import numpy as np
import torch
import torch.nn.functional as F
from skimage import io
from torchvision import transforms
from skimage.feature import blob_log
from skimage.draw import disk
import math
import os


'''
Image related stuff
'''


def normalise_img(img, img_out_range = [0,1]): #y
    img_out = (img-img.min())/(img.max()-img.min())*(img_out_range[1] - img_out_range[0]) + img_out_range[0]
    return img_out.astype(np.float32)
 

def check_outdir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
        print(f"Creating out_dir {dir_path}")
        return 0  
    

def calc_mask(img): #y
    blobs = blob_log(img, max_sigma=20, min_sigma=2, num_sigma=15, threshold=0.3)
    mask = np.zeros(img.shape, dtype=bool)

    for cy, cx, r in blobs:
        rr, cc = disk((cy, cx), np.sqrt(2)*r*1.15, shape=img.shape)
        mask[rr, cc] = True

    return mask


def calc_denoiser_stats(img, mask = None, mask_r_scaling = 1.2):#y
    
    if mask is None:
        blobs = blob_log(img, max_sigma=20, min_sigma=2, num_sigma=15, threshold=0.3)
        mask = np.zeros(img.shape, dtype=bool)
    
        for cy, cx, r in blobs:
            rr, cc = disk((cy, cx), np.sqrt(2)*r*mask_r_scaling, shape=img.shape)
            mask[rr, cc] = True

    particle_pixels = img[mask == 1]
    bg_pixels = img[mask == 0]
    mu_signal = max(particle_pixels.mean(),1e-9)
    sigma_signal = particle_pixels.std()
    mu_bg = bg_pixels.mean() 
    sigma_bg = max(bg_pixels.std(),1e-9)

    SNR_dB = 20*math.log10((mu_signal)/sigma_bg)
    SNR = mu_signal/sigma_bg

    out_dict = {'mu_signal': mu_signal,
                'sigma_signal': sigma_signal,
                'mu_background': mu_bg,
                'sigma_background': sigma_bg,
                'SNR_dB': SNR_dB,
                'SNR': SNR,
                'SNR_map': SNR/(SNR + 1),
                'contrast': (mu_signal - mu_bg)}
    return out_dict


def batch_validation_stats(imgs, masks): #y
    """
    val_data: [N, 2, H, W] tensor
              channel 0 = image, channel 1 = mask
    Returns dict of averaged stats across the batch.
    """
    
    N = imgs.shape[0]

    # Prepare accumulators
    mu_signal_list = []
    sigma_signal_list = []
    mu_bg_list = []
    sigma_bg_list = []
    SNR_list = []
    SNR_dB_list = []
    contrast_list = []

    for i in range(N):
        img = imgs[i,0]   # [H,W]
        mask = masks[i,0] # [H,W]

        # Boolean masks
        mask_bool = mask.bool()
        bg_bool = ~mask_bool

        # particle and background pixels
        particle_pixels = img[mask_bool]
        bg_pixels       = img[bg_bool]

        # handle empty masks
        if particle_pixels.numel() == 0:
            mu_signal    = img.new_tensor(0.0)
            sigma_signal = img.new_tensor(1e-9)          
        else:
            mu_signal = torch.clamp(particle_pixels.mean(), min=1e-9)
            sigma_signal = particle_pixels.std()

        if bg_pixels.numel() == 0:
            mu_bg    = img.new_tensor(0.0)
            sigma_bg = img.new_tensor(1e-9)
        else:
            mu_bg = bg_pixels.mean()
            sigma_bg = torch.clamp(bg_pixels.std(), min=1e-9)

        # SNR calculation
        SNR = mu_signal / sigma_bg
        SNR_dB = 20 * torch.log10(mu_signal / sigma_bg)

        # contrast
        contrast = mu_signal - mu_bg

        # accumulate
        mu_signal_list.append(mu_signal)
        sigma_signal_list.append(sigma_signal)
        mu_bg_list.append(mu_bg)
        sigma_bg_list.append(sigma_bg)
        SNR_list.append(SNR)
        SNR_dB_list.append(SNR_dB)
        contrast_list.append(contrast)

    # convert to tensors
    mu_signal_list = torch.stack(mu_signal_list)
    sigma_signal_list = torch.stack(sigma_signal_list)
    mu_bg_list = torch.stack(mu_bg_list)
    sigma_bg_list = torch.stack(sigma_bg_list)
    SNR_list = torch.stack(SNR_list)
    SNR_dB_list = torch.stack(SNR_dB_list)
    contrast_list = torch.stack(contrast_list)

    # average across batch
    out_dict = {
        'mu_signal': mu_signal_list.mean().item(),
        'sigma_signal': sigma_signal_list.mean().item(),
        'mu_background': mu_bg_list.mean().item(),
        'sigma_background': sigma_bg_list.mean().item(),
        'SNR': SNR_list.mean().item(),
        'SNR_map': SNR_list.mean().item()/(SNR_list.mean().item() + 1),
        'SNR_dB': SNR_dB_list.mean().item(),
        'contrast': contrast_list.mean().item()
    }

    return out_dict


'''
NN related stuff
'''

def img_to_tensor(fullfile_img2read):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img = io.imread(fullfile_img2read)  # shape: [H, W]
    img_tensor = normalise_img(img)          
    img_tensor = transforms.ToTensor()(img_tensor).unsqueeze(0).to(device)  # [1, 1, H, W]

    return img_tensor


def store_image_tensor_from_model(model, img_tensor, batch_processing = False, device = 'cuda', unet_depth = 4): #y
    img_tensor = img_tensor.to(device)
    B, C, H, W = img_tensor.shape
    pad_h = ((2 ** unet_depth)- H % (2 ** unet_depth)) % (2 ** unet_depth)
    pad_w = ((2 ** unet_depth)- W % (2 ** unet_depth)) % (2 ** unet_depth)
    img_padded = F.pad(img_tensor, (0, pad_w, 0, pad_h), mode='reflect')

    model.eval()
    # Forward pass
    with torch.no_grad():
        if not batch_processing: # Required to not run out of GPU memory
            denoised = model(img_padded[0:1])
            for i in range(1,img_padded.shape[0]):
                denoised = torch.cat([denoised, model(img_padded[i:i+1])],dim = 0)
        else:
            denoised = model(img_padded)

    denoised_cropped = denoised[:, :, :H, :W]
    return denoised_cropped


def store_image_from_model(model, img, unet_depth = 4): #y
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()  # Set to evaluation mode

    img = normalise_img(img)          
    img_tensor = transforms.ToTensor()(img).unsqueeze(0).to(device)  # [1, 1, H, W]

    B, C, H, W = img_tensor.shape
    pad_h = ((2 ** unet_depth)- H % (2 ** unet_depth)) % (2 ** unet_depth)
    pad_w = ((2 ** unet_depth)- W % (2 ** unet_depth)) % (2 ** unet_depth)
    img_padded = F.pad(img_tensor, (0, pad_w, 0, pad_h), mode='reflect')

    # Forward pass
    with torch.no_grad():
        denoised = model(img_padded)

    denoised_cropped = denoised[:, :, :H, :W]
    # Convert to NumPy
    denoised_np = denoised_cropped.squeeze().cpu().clamp(0, 1).numpy()
    
    return denoised_np

def store_patched_image_from_model(model, 
                                   fullfile_img2read, 
                                   patch_size=128, 
                                   device='cuda'):
    
    model.eval()  # Evaluation mode
    stride = int(patch_size/2)
    # Load and preprocess image
    img = io.imread(fullfile_img2read)                  # shape: [H, W]
    img_proc = normalise_img(img)                     
    img_tensor = transforms.ToTensor()(img_proc).to(device)  # [1, H, W]
    
    C, H, W = img_tensor.shape
    img_tensor = img_tensor.unsqueeze(0)  # [1, 1, H, W]

    # Optional: pad image to fit patch grid
    pad_h = (patch_size - H % patch_size) % patch_size
    pad_w = (patch_size - W % patch_size) % patch_size
    img_tensor = F.pad(img_tensor, (0, pad_w, 0, pad_h), mode='reflect')  # [1, 1, H', W']

    _, _, H_pad, W_pad = img_tensor.shape
    output = torch.zeros_like(img_tensor)
    weight = torch.zeros_like(img_tensor)

    # Patch-wise inference
    with torch.no_grad():
        for y in range(0, H_pad - patch_size + 1, stride):
            for x in range(0, W_pad - patch_size + 1, stride):
                patch = img_tensor[:, :, y:y+patch_size, x:x+patch_size]
                out = model(patch)
                output[:, :, y:y+patch_size, x:x+patch_size] += out
                weight[:, :, y:y+patch_size, x:x+patch_size] += 1

    # Normalize overlapping regions
    output /= weight
    output = output[:, :, :H, :W]  # Remove padding

    # Convert to numpy
    denoised_np = output.squeeze().cpu().clamp(0, 1).numpy()
    return denoised_np


