import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))
import torch
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from skimage import io
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from skimage.feature import blob_log

from .util import normalise_img, preprocessing_despeckler, image_similarity
from .util import inference_from_image as inference_despeckler 
from .models.cond_unet import Unet
from denoiser.models.select_model import load_model_from_json
from denoiser.util import store_image_from_model as inference_denoiser

plt.rcParams["text.usetex"] = True

plot_option = "PTV" # Select from "SSIM" or "PTV"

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


# PTV displacement function
from skimage.feature import blob_log
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

def ptv_displacement(
    img_1,
    img_2,
    min_sigma=2.0,
    max_sigma=20.0,
    num_sigma=10,
    detection_threshold=0.3,
    max_match_distance=10.0,
    refine_centroids=True
):
    """
    Detect and match particles between two images using blob detection
    and the Hungarian assignment algorithm.

    Parameters
    ----------
    img_1 : ndarray
        Reference grayscale or RGB image.
    img_2 : ndarray
        Target grayscale or RGB image.
    min_sigma : float
        Minimum particle detection scale (pixels).
    max_sigma : float
        Maximum particle detection scale (pixels).
    num_sigma : int
        Number of scales considered by the blob detector.
    detection_threshold : float
        Blob detection threshold after image normalization.
    max_match_distance : float
        Maximum permitted distance between matched particles (pixels).

    Returns
    -------
    results : dict
        Contains displacement metrics, particle coordinates,
        and individual particle displacement vectors.
    """

    def refine_centroid(image, x0, y0, radius=4):

        x0 = int(round(x0))
        y0 = int(round(y0))
    
        y_min = max(0, y0 - radius)
        y_max = min(image.shape[0], y0 + radius + 1)
        x_min = max(0, x0 - radius)
        x_max = min(image.shape[1], x0 + radius + 1)
    
        patch = image[y_min:y_max, x_min:x_max].astype(float)
    
        yy, xx = np.mgrid[y_min:y_max, x_min:x_max]
    
        total_intensity = np.sum(patch)
    
        if total_intensity <= 0:
            return float(x0), float(y0)
    
        x_c = np.sum(xx * patch) / total_intensity
        y_c = np.sum(yy * patch) / total_intensity
    
        return x_c, y_c

    def detect_particles(image):
        # Laplacian-of-Gaussian blob detection
        blobs = blob_log(
            image,
            min_sigma=min_sigma,
            max_sigma=max_sigma,
            num_sigma=num_sigma,
            threshold=detection_threshold,
            overlap=0.5,
        )
        
        if refine_centroids:
            particles = []
            for y, x, sigma in blobs:
                x_refined, y_refined = refine_centroid(image, x, y, radius=8)
                particles.append([x_refined, y_refined])
            return np.asarray(particles)
        else:    
            # blob_log returns (y, x, sigma)
            return blobs[:, :2][:, ::-1]  # Convert to (x, y)

    if img_1.shape != img_2.shape:
        raise ValueError("Reference and target images must have the same shape.")

    # Detect particle centroids
    particles_img1 = detect_particles(img_1)
    particles_img2 = detect_particles(img_2)

    n_p_img1 = len(particles_img1)
    n_p_img2 = len(particles_img2)

    # Handle cases with no detected particles
    if n_p_img1 == 0 or n_p_img2 == 0:
        return {
            "ptv_rms": np.nan,
            "mean_displacement": np.nan,
            "median_displacement": np.nan,
            "max_displacement": np.nan,
            "p75_displacement": np.nan,
            "p80_displacement": np.nan,
            "p90_displacement": np.nan,
            "matching_rate": 0.0,
            "n_particle_img1": n_p_img1,
            "n_particle_img2": n_p_img2,
            "n_matched": 0,
            "reference_coordinates": np.empty((0, 2)),
            "target_coordinates": np.empty((0, 2)),
            "displacements": np.empty((0, 2)),
            "displacement_magnitudes": np.empty(0),
        }

    # Calculate distances between all detected particles
    distances = cdist(particles_img1, particles_img2)

    # Hungarian assignment with dummy columns.
    # This allows reference particles to remain unmatched.
    dummy_cost = (n_p_img1 + 1) * (max_match_distance + 1)

    cost = np.full(
        (n_p_img1, n_p_img2 + n_p_img1),
        dummy_cost,
        dtype=float
    )

    valid = distances <= max_match_distance

    cost[:, :n_p_img2] = np.where(
        valid,
        distances,
        2 * dummy_cost
    )

    row_ind, col_ind = linear_sum_assignment(cost)

    # Retain only actual particle matches
    matched = col_ind < n_p_img2

    row_ind = row_ind[matched]
    col_ind = col_ind[matched]

    img1_matched = particles_img1[row_ind]
    img2_matched = particles_img2[col_ind]

    # Displacement vectors: target - reference
    displacements = img2_matched - img1_matched

    displacement_magnitudes = np.linalg.norm(
        displacements, axis=1
    )

    n_matched = len(displacement_magnitudes)

    # Calculate metrics
    ptv_rms = np.sqrt(np.mean(displacement_magnitudes ** 2))
    mean_displacement = np.mean(displacement_magnitudes)
    median_displacement = np.median(displacement_magnitudes)
    max_displacement = np.max(displacement_magnitudes)
    p75_displacement = np.percentile(displacement_magnitudes, 75)
    p80_displacement = np.percentile(displacement_magnitudes, 80)
    p90_displacement = np.percentile(displacement_magnitudes, 90)
    
    matching_rate = 100.0 * n_matched / n_p_img1

    return {
        "ptv_rms": ptv_rms,
        "mean_displacement": mean_displacement,
        "median_displacement": median_displacement,
        "max_displacement": max_displacement,
        "p75_displacement": p75_displacement,
        "p80_displacement": p80_displacement,
        "p90_displacement": p90_displacement,
        "matching_rate": matching_rate,
        "n_particle_img1": n_p_img1,
        "n_particle_img2": n_p_img2,
        "n_matched": n_matched,
        "reference_coordinates": img1_matched,
        "target_coordinates": img2_matched,
        "displacements": displacements,
        "displacement_magnitudes": displacement_magnitudes,
    }
    
def plot_ptv_displacements(
    reference,
    results,
    arrow_scale=1.0,
    figsize=(12, 8),
    titles = None,
):
    """
    Visualise matched particle positions and displacement vectors.

    Parameters
    ----------
    reference : list of ndarray
        Reference grayscale or RGB image.
    results : list of dict
        Output dictionary from ptv_displacement().
    arrow_scale : float
        Scaling factor for displayed displacement vectors.
        1.0 corresponds to the actual displacement in pixels.
    show_unmatched : bool
        If True, also display unmatched reference particles.
    figsize : tuple
        Figure dimensions.
    """

    
    if len(reference) != len(results):
        raise TypeError("Expecting two lists with the same length for reference and results")#
        
    if not isinstance(reference,list) or not isinstance(results,list):
        raise TypeError("Expecting a list as input")

    if titles is not None:
        if len(titles) != len(reference):
            raise TypeError("List of titles must be the same length as references")

    fig, ax = plt.subplots(figsize=figsize, ncols=len(reference))
    for iter_res, i_res in enumerate(results):
        
        # Display reference image
        ax[iter_res].imshow(reference[iter_res], cmap="gray")

        ref = i_res["reference_coordinates"]
        tgt = i_res["target_coordinates"]
        disp = i_res["displacements"]

        # Matched reference particle positions
        if len(ref) > 0:

            ax[iter_res].scatter(
                ref[:, 0],
                ref[:, 1],
                s=50,
                facecolors="none",
                edgecolors="lime",
                label="Reference particles",
            )

            # Displacement vectors
            ax[iter_res].quiver(
                ref[:, 0],
                ref[:, 1],
                disp[:, 0],
                disp[:, 1],
                angles="xy",
                scale_units="xy",
                scale=1.0 / arrow_scale,
                color="magenta",
                width=0.005,
                label="Particle displacement",
            )
        
        if titles is not None:
            ax[iter_res].set_title(
                f"{titles[iter_res]}: "
                f"PTV RMS: {i_res['ptv_rms']:.3f} px | "
                f"n_match: {i_res['n_matched']}"
            )
        else:
            ax[iter_res].set_title(
                f"PTV RMS: {i_res['ptv_rms']:.3f} px | "
                f"n_match: {i_res['n_matched']}"
            )

        ax[iter_res].set_xlim(0, reference[iter_res].shape[1])
        ax[iter_res].set_ylim(reference[iter_res].shape[0], 0)
        ax[iter_res].set_xticks([])
        ax[iter_res].set_yticks([])
        ax[iter_res].set_aspect("equal")

    plt.tight_layout()
    plt.show()

# Read model parameters and weights
model_path_desp = project_root / "model_weights" / "Iden_EncFiLM" / "checkpoint_best_val.pt"
print(f"Loading model from {model_path_desp}")
state_dict_despeckle = torch.load(model_path_desp, weights_only = False)
hparams_despeckle = state_dict_despeckle['config']
weights_despeckle = state_dict_despeckle['model_state_dict']

model_path_denoiser = project_root.parent / "denoiser" / "model_weights_denoiser" / "hparams_trial14.json"

print(f"Loading model from {model_path_denoiser}\n")

# Initialise models
model_denoise = load_model_from_json(model_path_denoiser)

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

# Image Paths
image_sup_path = project_root.parent / "data" 
print(image_sup_path)
img_A11_path = image_sup_path / "02_processed_data" / "Seq_06" / "OP_04" / "Seq06_OP04_img016.tif"
img_A12_path = image_sup_path / "02_processed_data" / "Seq_06" / "OP_04" / "Seq06_OP04_img004.tif"
img_A2_path  = image_sup_path / "02_processed_data" / "Seq_06" / "OP_06" / "Seq06_OP06_img002.tif"
img_B_path   = image_sup_path / "02_processed_data" / "Seq_06" / "OP_05" / "Seq06_OP05_img002.tif"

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

if plot_option == "PTV":
    print("Calculating PTV displacements...")
    
    print("Iden A11-A12")
    PTV_Iden_A11_A12 = ptv_displacement(I_A11_den, I_A12_den)
    print("Iden A1-A2")
    PTV_Iden_A1_A2   = ptv_displacement(I_A11_den, I_A2_den)
    print("Iden A-B")
    PTV_Iden_A_B     = ptv_displacement(I_A11_den, I_B_den)
    print("Irec A11-A12")
    PTV_Irec_A11_A12 = ptv_displacement(I_A11_rec, I_A12_rec)
    print("Irec A1-A2")
    PTV_Irec_A1_A2   = ptv_displacement(I_A11_rec, I_A2_rec)
    print("Irec A-B")
    PTV_Irec_A_B     = ptv_displacement(I_A11_rec, I_B_rec)
    
    
    arrow_scale = 30
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2,3,1)
    ref = PTV_Iden_A11_A12["reference_coordinates"]
    disp = PTV_Iden_A11_A12["displacements"]
    plt.imshow(I_A12_den, cmap="gray")
    plt.scatter(ref[:, 0],ref[:, 1],s=50,facecolors="none",edgecolors="lime")
    plt.quiver(ref[:, 0],ref[:, 1],disp[:, 0],disp[:, 1],angles="xy",scale_units="xy",scale=1.0 / arrow_scale,color="magenta",width=0.005)
    plt.xticks([])
    plt.yticks([])
    plt.title(f"Iden A11-A12: PTV RMS: {PTV_Iden_A11_A12['ptv_rms']:.3f} px | n_match: {PTV_Iden_A11_A12['n_matched']}")
    
    plt.subplot(2,3,2)
    ref = PTV_Iden_A1_A2["reference_coordinates"]
    disp = PTV_Iden_A1_A2["displacements"]
    plt.imshow(I_A2_den, cmap="gray")
    plt.scatter(ref[:, 0],ref[:, 1],s=50,facecolors="none",edgecolors="lime")
    plt.quiver(ref[:, 0],ref[:, 1],disp[:, 0],disp[:, 1],angles="xy",scale_units="xy",scale=1.0 / arrow_scale,color="magenta",width=0.005)
    plt.xticks([])
    plt.yticks([])
    plt.title(f"Iden A1-A2: PTV RMS: {PTV_Iden_A1_A2['ptv_rms']:.3f} px | n_match: {PTV_Iden_A1_A2['n_matched']}")
    
    plt.subplot(2,3,3)
    ref = PTV_Iden_A_B["reference_coordinates"]
    disp = PTV_Iden_A_B["displacements"]
    plt.imshow(I_B_den, cmap="gray")
    plt.scatter(ref[:, 0],ref[:, 1],s=50,facecolors="none",edgecolors="lime")
    plt.quiver(ref[:, 0],ref[:, 1],disp[:, 0],disp[:, 1],angles="xy",scale_units="xy",scale=1.0 / arrow_scale,color="magenta",width=0.005)
    plt.xticks([])
    plt.yticks([])
    plt.title(f"Iden A-B: PTV RMS: {PTV_Iden_A_B['ptv_rms']:.3f} px | n_match: {PTV_Iden_A_B['n_matched']}")
    
    plt.subplot(2,3,4)
    ref = PTV_Irec_A11_A12["reference_coordinates"]
    disp = PTV_Irec_A11_A12["displacements"]
    plt.imshow(I_A12_rec, cmap="gray")
    plt.scatter(ref[:, 0],ref[:, 1],s=50,facecolors="none",edgecolors="lime")
    plt.quiver(ref[:, 0],ref[:, 1],disp[:, 0],disp[:, 1],angles="xy",scale_units="xy",scale=1.0 / arrow_scale,color="magenta",width=0.005)
    plt.xticks([])
    plt.yticks([])
    plt.title(f"Irec A11-A12: PTV RMS: {PTV_Irec_A11_A12['ptv_rms']:.3f} px | n_match: {PTV_Irec_A11_A12['n_matched']}")
    
    plt.subplot(2,3,5)
    ref = PTV_Irec_A1_A2["reference_coordinates"]
    disp = PTV_Irec_A1_A2["displacements"]
    plt.imshow(I_A2_rec, cmap="gray")
    plt.scatter(ref[:, 0],ref[:, 1],s=50,facecolors="none",edgecolors="lime")
    plt.quiver(ref[:, 0],ref[:, 1],disp[:, 0],disp[:, 1],angles="xy",scale_units="xy",scale=1.0 / arrow_scale,color="magenta",width=0.005)
    plt.xticks([])
    plt.yticks([])
    plt.title(f"Irec A1-A2: PTV RMS: {PTV_Irec_A1_A2['ptv_rms']:.3f} px | n_match: {PTV_Irec_A1_A2['n_matched']}")
    
    plt.subplot(2,3,6)
    ref = PTV_Irec_A_B["reference_coordinates"]
    disp = PTV_Irec_A_B["displacements"]
    plt.imshow(I_B_rec, cmap="gray")
    plt.scatter(ref[:, 0],ref[:, 1],s=50,facecolors="none",edgecolors="lime")
    plt.quiver(ref[:, 0],ref[:, 1],disp[:, 0],disp[:, 1],angles="xy",scale_units="xy",scale=1.0 / arrow_scale,color="magenta",width=0.005)
    plt.xticks([])
    plt.yticks([])
    plt.title(f"Irec A-B: PTV RMS: {PTV_Irec_A_B['ptv_rms']:.3f} px | n_match: {PTV_Irec_A_B['n_matched']}")
    
    plt.tight_layout()
    plt.show()
    
elif plot_option == "SSIM":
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
