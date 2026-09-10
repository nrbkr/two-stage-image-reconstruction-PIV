import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))
import torch
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from skimage import io
from .util import normalise_img, preprocessing_despeckler, image_similarity
from .util import inference_from_image as inference_despeckler 
from .models.cond_unet import Unet
from denoiser.models.select_model import select_model as select_model_denoiser
from denoiser.util import store_image_from_model as inference_denoiser

plt.rcParams["text.usetex"] = True

# load meta-data
def create_meta_vec(image_dist_path, image_ref_path, model_path):
    """
    The order is really important here as the meta-data is constructed with 1) distorted image and 2) reference
    Otherwise the model will not perform well
    """
    # Load model parameters --> Required for meta-data normalisation
    state_dict_path_despeckle = model_path
    state_dict_despeckle = torch.load(state_dict_path_despeckle, weights_only = False)
    hparams_despeckle = state_dict_despeckle['config']
    
    # Read meta-data and create vector
    csv_file_dist = image_dist_path.stem.split("_")[0] + "_" + image_dist_path.stem.split("_")[1] + "_metadata.csv"
    csv_file_ref = image_ref_path.stem.split("_")[0] + "_" + image_ref_path.stem.split("_")[1] + "_metadata.csv"
    df_meta_dist = pd.read_csv(image_dist_path.parent / csv_file_dist)
    df_meta_ref = pd.read_csv(image_ref_path.parent / csv_file_ref)
    df_tmp_dist = df_meta_dist[df_meta_dist["IMG_ID"].astype(str) == str(image_dist_path.name)]
    df_tmp_ref = df_meta_ref[df_meta_ref["IMG_ID"].astype(str) == str(image_ref_path.name)]
    meta_dist = df_tmp_dist[hparams_despeckle["meta_cols"][0:int(len(hparams_despeckle["meta_cols"])/2)]].values[0]
    meta_ref = df_tmp_ref[hparams_despeckle["meta_cols"][0:int(len(hparams_despeckle["meta_cols"])/2)]].values[0]
    meta = np.concatenate((meta_dist, meta_ref))
    return meta


# Read model parameters and weights
model_path_desp = project_root / "model_weights" / "trial_op_loss_test_SSIM_loss_L2_BASELINE" / "checkpoint_best_val.pt"
print(f"Loading model from {model_path_desp}")
state_dict_despeckle = torch.load(model_path_desp, weights_only = False)
hparams_despeckle = state_dict_despeckle['config']
weights_despeckle = state_dict_despeckle['model_state_dict']

model_path_denoiser = project_root.parent / "denoiser" / "model_weights_denoiser" / "model_denoiser_105.pt"
print(f"Loading model from {model_path_denoiser}\n")
state_dict_denoise = torch.load(model_path_denoiser, weights_only = False)
hparams_denoise = state_dict_denoise['config']
weights_denoise = state_dict_denoise['model_state_dict']

# Initialise models
model_despeckle = Unet(
    n_channel_in    = 1,
    n_channel_out   = 2,
    n_base_channels = hparams_despeckle['n_base_channels'],
    residual        = hparams_despeckle['residual'],
    down            = hparams_despeckle['down'],
    up              = hparams_despeckle['up'],
    activation      = hparams_despeckle['activation'],
    norm            = hparams_despeckle['norm'],
    film_enc        = hparams_despeckle['film_enc'],
    film_dec        = hparams_despeckle['film_dec'],
    film_z_dim      = len(hparams_despeckle['meta_cols'])
).to(hparams_despeckle['device'])
model_despeckle.load_state_dict(weights_despeckle)
model_despeckle.eval()  

model_denoise = select_model_denoiser(hparams_denoise) 
model_denoise.load_state_dict(weights_denoise)
model_denoise.eval()


# Image Paths
image_sup_path = project_root.parent / "data" / "IMG_Sequences_dataset"
print(image_sup_path)
img_A11_path = image_sup_path / "02_processed_data" / "Seq_04" / "OP_04" / "Seq04_OP04_img016.tif"
img_A12_path = image_sup_path / "02_processed_data" / "Seq_04" / "OP_04" / "Seq04_OP04_img004.tif"
img_A2_path  = image_sup_path / "02_processed_data" / "Seq_04" / "OP_06" / "Seq04_OP06_img002.tif"
img_B_path   = image_sup_path / "02_processed_data" / "Seq_04" / "OP_05" / "Seq04_OP05_img002.tif"

# Denoising and normalising images
I_A11_raw = io.imread(img_A11_path)
I_A12_raw = io.imread(img_A12_path)
I_A2_raw = io.imread(img_A2_path)
I_B_raw = io.imread(img_B_path)

I_A11_den =  normalise_img(inference_denoiser(model_denoise, I_A11_raw)) 
I_A12_den =  normalise_img(inference_denoiser(model_denoise, I_A12_raw))  
I_A2_den  =  normalise_img(inference_denoiser(model_denoise, I_A2_raw))  
I_B_den   =  normalise_img(inference_denoiser(model_denoise, I_B_raw))  


# Building meta data vectors for each image pair
meta_A11_A12 = create_meta_vec(img_A12_path, img_A11_path, model_path_desp)
meta_A1_A2   = create_meta_vec(img_A2_path,  img_A11_path, model_path_desp)
meta_A_B     = create_meta_vec(img_B_path,   img_A11_path, model_path_desp)


# Despeckling
I_A11_rec                   = preprocessing_despeckler(I_A11_den) # Only pre-pro required to ensure same size
I_A12_rec, dx_A12, dy_A12   = inference_despeckler(I_A12_den, meta_A11_A12, hparams_despeckle, model_despeckle)
I_A2_rec,  dx_A2, dy_A2     = inference_despeckler(I_A2_den, meta_A1_A2, hparams_despeckle, model_despeckle)
I_B_rec,   dx_B, dy_B       = inference_despeckler(I_B_den, meta_A_B, hparams_despeckle, model_despeckle)

# Similarity maps
method = 'ssim'
S_map_den_A11_A12, _    = image_similarity(I_A11_den, I_A12_den, option=method)
S_map_den_A1_A2, _      = image_similarity(I_A11_den, I_A2_den, option=method)
S_map_den_A_B, _        = image_similarity(I_A11_den, I_B_den, option=method)
S_map_rec_A11_A12, _    = image_similarity(I_A11_rec, I_A12_rec, option=method)
S_map_rec_A1_A2, _      = image_similarity(I_A11_rec, I_A2_rec, option=method)
S_map_rec_A_B, _        = image_similarity(I_A11_rec, I_B_rec, option=method)

# # plotting
sub_col = 6
sub_row = 3
vmax_dx = 5
vmax_dy = 5
cmap_S = 'inferno'

plt.figure(figsize=(10, 8))
plt.subplot(sub_row, sub_col, 1)
plt.imshow(I_A12_raw, cmap='gray')
plt.title(r"$I_{raw,A12}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, 2)
plt.imshow(I_A12_den, cmap='gray')
plt.title(r"$I_{den,A12}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, 3)
plt.imshow(dx_A12, cmap= "coolwarm", vmin=-vmax_dx, vmax=vmax_dx)
plt.title(r"$dx_{A11-A12}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, 4)
plt.imshow(dy_A12, cmap= "coolwarm", vmin=-vmax_dy, vmax=vmax_dy)
plt.title(r"$dy_{A11-A12}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, 5)
plt.imshow(S_map_den_A11_A12, cmap=cmap_S, vmin = -1, vmax = 1)
plt.title(r"$S_{den,A11-A12}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, 6)
plt.imshow(S_map_rec_A11_A12, cmap=cmap_S, vmin = -1, vmax = 1)
plt.title(r"$S_{rec,A11-A12}$")
plt.xticks([])
plt.yticks([])


plt.subplot(sub_row, sub_col, sub_col+1)
plt.imshow(I_A2_raw, cmap='gray')
plt.title(r"$I_{raw,A2}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, sub_col+2)
plt.imshow(I_A2_den, cmap='gray')
plt.title(r"$I_{den,A2}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, sub_col+3)
plt.imshow(dx_A2, cmap= "coolwarm", vmin=-vmax_dx, vmax=vmax_dx)
plt.title(r"$dx_{A11-A2}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, sub_col+4)
plt.imshow(dy_A2, cmap= "coolwarm", vmin=-vmax_dy, vmax=vmax_dy)
plt.title(r"$dy_{A11-A2}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, sub_col+5)
plt.imshow(S_map_den_A1_A2, cmap=cmap_S, vmin = -1, vmax = 1)
plt.title(r"$S_{den,A1-A2}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, sub_col+6)
plt.imshow(S_map_rec_A1_A2, cmap=cmap_S, vmin = -1, vmax = 1)
plt.title(r"$S_{rec,A1-A2}$")
plt.xticks([])
plt.yticks([])


plt.subplot(sub_row, sub_col, 2*sub_col+1)
plt.imshow(I_B_raw, cmap='gray')
plt.title(r"$I_{raw,B}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, 2*sub_col+2)
plt.imshow(I_B_den, cmap='gray')
plt.title(r"$I_{den,B}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, 2*sub_col+3)
plt.imshow(dx_B, cmap= "coolwarm", vmin=-vmax_dx, vmax=vmax_dx)
plt.title(r"$dx_{A11-B}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, 2*sub_col+4)
plt.imshow(dy_B, cmap= "coolwarm", vmin=-vmax_dy, vmax=vmax_dy)
plt.title(r"$dy_{A11-B}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, 2*sub_col+5)
plt.imshow(S_map_den_A_B, cmap=cmap_S, vmin = -1, vmax = 1)
plt.title(r"$S_{den,A-B}$")
plt.xticks([])
plt.yticks([])
plt.subplot(sub_row, sub_col, 2*sub_col+6)
plt.imshow(S_map_rec_A_B, cmap=cmap_S, vmin = -1, vmax = 1)
plt.title(r"$S_{rec,A-B}$")
plt.xticks([])
plt.yticks([])

plt.tight_layout()
plt.show()
