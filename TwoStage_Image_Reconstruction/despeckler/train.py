import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import time
import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))
from .models.cond_unet import Unet
from .util import warp_image, image_similarity
from .losses import select_loss_function
import wandb
import numpy as np
from skimage import io
from .util import preprocessing_despeckler, inference_from_path, gpu_cooling, get_gpu_temp
from matplotlib import pyplot as plt
import pandas as pd

def evaluate(model, dataset, device):
    """
    Runs inference on a dataset and returns the mean reconstruction
    and smoothness losses. Used for test set evaluation at the end
    of each trial.
    """
    TestLoader = DataLoader(
            dataset,
            batch_size  = 1,
            shuffle     = False,
            num_workers = 0, 
            pin_memory=True
        )
    model.eval()
    losses  = []
    loss_ratios = []
    loss_function = select_loss_function('SSIMLoss_L1') # Fixed to penalty-based similarity loss
    print(len(TestLoader))
    with torch.no_grad():
        for img_dist, img_gt, meta in TestLoader:
            img_dist = img_dist.to(device)
            img_gt   = img_gt.to(device)
            meta     = meta.to(device)
            displacement = model(img_dist, z_film = meta)
            img_recon    = warp_image(img_dist, displacement)
            
            loss = loss_function(img_recon, img_gt)
            loss_no_recon = loss_function(img_dist, img_gt)
            loss_ratio = loss/(loss_no_recon + 1e-8)
            losses.append(loss.item())
            loss_ratios.append(loss_ratio.item())
    
    return {
        'test/loss_mean'   : torch.tensor(losses).mean().item(),
        'test/loss_std'    : torch.tensor(losses).std().item(),
        'test/loss_ratio_mean' : torch.tensor(loss_ratios).mean().item(),
        'test/loss_ratio_std'  : torch.tensor(loss_ratios).std().item(),
    }

def _make_wandb_images_displacement(model, hparams, epoch):
    """
    Runs inference on a single test image and returns W&B Image objects
    for the distortion field and the reconstructed image.

    img_path:    path to the distorted test image (string or Path)
    meta_tensor: normalised metadata tensor [1, z_dim] already on CPU
    """

    df = pd.read_csv(hparams['df_path'])
    df_tmp = df[df['image_path'].astype(str) == str(hparams['viz_img_path'])]

    img_raw_np = preprocessing_despeckler(io.imread(df_tmp['image_path'].values[0]),hparams['downsample_scale'])
    img_gt_np = preprocessing_despeckler(io.imread(df_tmp['gt_path'].values[0]),hparams['downsample_scale'])
    img_recon_np, dx, dy = inference_from_path(hparams['viz_img_path'], hparams, model)

    # Image01 --> 2x2 with raw, recon, dx, dy
    # Symmetric normalisation for coolwarm — zero displacement = white
    max_abs  = max(np.abs(dx).max(), np.abs(dy).max(), 1e-8)

    fig_im1, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig_im1.subplots_adjust(wspace=0.05, hspace=0.3)

    axes[0, 0].imshow(img_raw_np, cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('distorted')
    axes[0, 0].axis('off')

    axes[1, 0].imshow(img_recon_np, cmap='gray', vmin=0, vmax=1)
    axes[1, 0].set_title('reconstructed')
    axes[1, 0].axis('off')

    im_dx = axes[0, 1].imshow(dx, cmap='coolwarm', vmin=-max_abs, vmax=max_abs)
    axes[0, 1].set_title('dx')
    axes[0, 1].axis('off')
    fig_im1.colorbar(im_dx, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im_dy = axes[1, 1].imshow(dy, cmap='coolwarm', vmin=-max_abs, vmax=max_abs)
    axes[1, 1].set_title('dy')
    axes[1, 1].axis('off')
    fig_im1.colorbar(im_dy, ax=axes[1, 1], fraction=0.046, pad=0.04)
    fig_im1.suptitle(f'Epoch {epoch}', y=0.95)

    wandb_img_displacement = wandb.Image(fig_im1)
    plt.close(fig_im1)
    return wandb_img_displacement

def _make_wandb_images_similarity(model, hparams, epoch):

    df = pd.read_csv(hparams['df_path'])
    df_tmp = df[df['image_path'].astype(str) == str(hparams['viz_img_path'])]
    
    # downsample
    img_raw_np = preprocessing_despeckler(io.imread(df_tmp['image_path'].values[0]),hparams['downsample_scale'])
    img_gt_np = preprocessing_despeckler(io.imread(df_tmp['gt_path'].values[0]),hparams['downsample_scale'])
    img_recon_np, dx, dy = inference_from_path(hparams['viz_img_path'], hparams, model)
    diff_map_raw, pen_raw = image_similarity(img_raw_np,img_gt_np)
    diff_map_rec, pen_rec = image_similarity(img_recon_np, img_gt_np)

    # No downsampling
    hparams_no_ds = hparams.copy()
    hparams_no_ds['downsample_scale'] = 1
    img_raw_np = preprocessing_despeckler(io.imread(df_tmp['image_path'].values[0]),hparams_no_ds['downsample_scale'])
    img_gt_np = preprocessing_despeckler(io.imread(df_tmp['gt_path'].values[0]),hparams_no_ds['downsample_scale'])
    img_recon_np, dx, dy = inference_from_path(hparams['viz_img_path'], hparams_no_ds, model)
    diff_map_raw_SSIM, pen_raw_SSIM = image_similarity(img_raw_np,img_gt_np, option = 'ssim')
    diff_map_rec_SSIM, pen_rec_SSIM = image_similarity(img_recon_np, img_gt_np, option = 'ssim')
    
    cmap = 'inferno'
    vmin = -1
    vmax = 1
    fs = 12
    fig_im2, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig_im2.suptitle(f'Epoch: {epoch:03d}', x=0.1, y=0.93, fontsize=fs)

    im_diff_raw = axes[0,0].imshow(diff_map_raw, cmap = cmap, vmin = vmin, vmax = vmax)
    fig_im2.colorbar(im_diff_raw, ax=axes[0,0], fraction=0.046, pad=0.04)
    # axes[0].set_grid(False)
    axes[0,0].set_title(f"Raw vs GT w/ ds >> P: {pen_raw:.2e}", fontsize=fs)

    im_diff_rec = axes[0,1].imshow(diff_map_rec, cmap = cmap, vmin = vmin, vmax = vmax)
    fig_im2.colorbar(im_diff_rec, ax=axes[0,1], fraction=0.046, pad=0.04)
    # axes[1].set_grid(False)
    axes[0,1].set_title(f"Rec vs GT w/ ds >> P: {pen_rec:.2e}", fontsize=fs)

    im_diff_raw = axes[1,0].imshow(diff_map_raw_SSIM, cmap = cmap, vmin = vmin, vmax = vmax)
    fig_im2.colorbar(im_diff_raw, ax=axes[1,0], fraction=0.046, pad=0.04)
    # axes[0].set_grid(False)
    axes[1,0].set_title(f"Raw vs GT SSIM >> P: {pen_raw_SSIM:.2e}", fontsize=fs)

    im_diff_rec = axes[1,1].imshow(diff_map_rec_SSIM, cmap = cmap, vmin = vmin, vmax = vmax)
    fig_im2.colorbar(im_diff_rec, ax=axes[1,1], fraction=0.046, pad=0.04)
    # axes[1].set_grid(False)
    axes[1,1].set_title(f"Rec vs GT SSIM >> P: {pen_rec_SSIM:.2e}", fontsize=fs)

    wandb_img_similarity = wandb.Image(fig_im2)
    plt.close(fig_im2)

    pen_ratio = pen_rec / (pen_raw + 1e-8)
    pen_ratio_SSIM = pen_rec_SSIM / (pen_raw_SSIM + 1e-8)
    return wandb_img_similarity, [pen_ratio, pen_ratio_SSIM]

def train(hparams, train_data, val_data, test_data = None):

    # --- Default params if not in hparams ---
    if 'num_workers' in hparams:
        n_workers = hparams['num_workers']
    else:
        n_workers = 0
    if 'lr_start' in hparams:
        lr_start = hparams['lr_start']
    else:
        lr_start = 1e-4
    if 'film_output' in hparams:
        film_output = hparams['film_output']
    else:
        film_output = False

    # Save dataset splits for reproducibility
    trial_dir = hparams['checkpoint_path'] / hparams['run_name']
    Path(trial_dir).mkdir(exist_ok=True)
    train_data.df.to_csv(trial_dir / 'train_set.csv', index=False)
    val_data.df.to_csv(  trial_dir / 'val_set.csv',   index=False)
    if test_data is not None:
        test_data.df.to_csv(trial_dir / 'test_set.csv', index=False)

    # --- Data ---
    train_loader = DataLoader(train_data, batch_size = hparams['batch_size'], shuffle=True,  num_workers = n_workers, pin_memory=True)
    val_loader   = DataLoader(val_data,   batch_size = hparams['batch_size'], shuffle=False, num_workers = n_workers, pin_memory=True)

    # --- Model ---
    model = Unet(
        n_base_channels = hparams['n_base_channels'],
        down            = hparams['down'],
        up              = hparams['up'],
        activation      = hparams['activation'],
        norm            = hparams['norm'],
        film_enc        = hparams['film_enc'],
        film_dec        = hparams['film_dec'],
        film_z_dim      = len(hparams['meta_cols']),
    ).to(hparams['device'])

    wandb.watch(model, log='gradients', log_freq=100)


    # --- Optimiser and scheduler ---
    optimizer = torch.optim.Adam(model.parameters(), lr = lr_start)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

    loss_function = select_loss_function(hparams['loss_function'])
    loss_function_val = select_loss_function('SSIMLoss_L1') 
    best_val_loss = float('inf')

    for epoch in range(hparams['n_epochs']):
        epoch_start_time = time.time()

# --- Training ---
        model.train()
        train_loss = 0.0
        film_accum_train  = {}

        tl_iter = 1
        dt_thermal_epoch = 0 # Required for overheating GPU
        for img_dist, img_gt, meta in train_loader:
            data_start = time.time()

            img_dist = img_dist.to(hparams['device'])
            img_gt = img_gt.to(hparams['device'])
            meta = meta.to(hparams['device'])
            
            # Forward pass
            if film_output is True:
                displacement, film_vals = model(img_dist, z_film=meta, return_film=True)
                # Accumulate per layer to write FiLM parameters to W&B at the end of the epoch
                for layer_name, vals in film_vals.items():
                    if layer_name not in film_accum_train:
                        film_accum_train[layer_name] = {'gamma': [], 'beta': []}
                    film_accum_train[layer_name]['gamma'].append(vals['gamma'])  # [B, C]
                    film_accum_train[layer_name]['beta'].append(vals['beta'])    # [B, C]
            
            else:
                displacement = model(img_dist, z_film = meta)

            img_recon    = warp_image(img_dist, displacement)
            loss = loss_function(img_recon, img_gt)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # to stabilise early training where displacement is near identity
            optimizer.step()
            train_loss += loss.item()

            # GPU cooling. Required to run locally
            dt_thermal_epoch = gpu_cooling() + dt_thermal_epoch

            tl_iter = tl_iter +1 
            print(f" Train --> {tl_iter}/{len(train_loader)} | loss: {loss:.2e} | "
                  f"time_per_iter: {time.time() - data_start:.2f}s | time_per_iter_avg: {(time.time() - epoch_start_time)/tl_iter:.2f}s | "
                  f"time_acum_epoch: {time.time() - epoch_start_time:.2f}s | T_GPU: {get_gpu_temp()}degC | dt_therm = {dt_thermal_epoch}s",end="\r")
            
        train_loss /= len(train_loader)

# --- Validation --- 
        model.eval()
        val_loss = 0.0
        film_accum_val  = {}

        epoch_end_time_train = time.time()
        epoch_time_train = epoch_end_time_train - epoch_start_time
        with torch.no_grad():
            vl_iter = 1
            for img_dist, img_gt, meta in val_loader:
                data_start = time.time()
                img_dist = img_dist.to(hparams['device'])
                img_gt   = img_gt.to(hparams['device'])
                meta     = meta.to(hparams['device'])

                # Forward pass
                if film_output is True:
                    displacement, film_vals = model(img_dist, z_film=meta, return_film=True)
                    # Accumulate per layer
                    for layer_name, vals in film_vals.items():
                        if layer_name not in film_accum_val:
                            film_accum_val[layer_name] = {'gamma': [], 'beta': []}
                        film_accum_val[layer_name]['gamma'].append(vals['gamma'])  # [B, C]
                        film_accum_val[layer_name]['beta'].append(vals['beta'])    # [B, C]

                else:
                    displacement = model(img_dist, z_film = meta)
                img_recon    = warp_image(img_dist, displacement)
                loss = loss_function_val(img_recon, img_gt)
                val_loss += loss.item()
                
                vl_iter = vl_iter + 1
                print(f" Val --> {vl_iter}/{len(val_loader)} | val_loss: {loss:.2e} | "
                  f"time_per_iter: {time.time() - data_start:.2f}s | time_per_iter_avg: {(time.time() - epoch_end_time_train)/vl_iter:.2f}s | "
                  f"time_acum_epoch: {time.time() - epoch_end_time_train:.2f}s",end="\r")


        val_loss /= len(val_loader)

        # Update lr if val_loss hits plateau
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        # --- W&B logging ---
        log_dict = {
            'train/loss'   : train_loss,
            'val/loss'     : val_loss,
            'train/lr'     : current_lr,
        }

        # --- Checkpoint ---
        if val_loss < best_val_loss:
            checkpoint_out_path = hparams['checkpoint_path'] / hparams['run_name'] / f"checkpoint_best_val.pt"
            print(checkpoint_out_path)
            best_val_loss = val_loss
            torch.save({
                'epoch'     : epoch,
                'model_state_dict'     : model.state_dict(),
                'optimizer' : optimizer.state_dict(),
                'val_loss'  : best_val_loss,
                'config'    : hparams
            }, checkpoint_out_path)
            print(f"  -> checkpoint saved (val loss {best_val_loss:.2e})")
            log_dict['best_val_loss'] = best_val_loss
        
        epoch_end_time = time.time()
        epoch_time_val = epoch_end_time - epoch_end_time_train
        epoch_time_total = epoch_end_time - epoch_start_time

        print(f"Epoch {epoch+1:04d} | train_loss: {train_loss:.2e} | val_loss: {val_loss:.2e} | "
              f"tot_time: {epoch_time_total:.2f}s | train_time: {epoch_time_train:.2f}s | val_time: {epoch_time_val:.2f}s | "
              f"current_lr: {current_lr:.1e}")

        # Write images to W&B
        wandb_img_dxy = _make_wandb_images_displacement(
                model, hparams, epoch + 1
            )
        wandb_img_similarity, penalty_ratio = _make_wandb_images_similarity(
                model, hparams, epoch + 1
            )
        log_dict['viz_dxy'] = wandb_img_dxy
        log_dict['viz_similarity'] = wandb_img_similarity
        log_dict['penalty_ratio'] = penalty_ratio[0]    
        log_dict['penalty_ratio_SSIM'] = penalty_ratio[1] 
        log_dict['epoch_time_train'] = epoch_time_train
        log_dict['epoch_time_val'] = epoch_time_val
        log_dict['epoch_time_total'] = epoch_time_total
        log_dict['dt_thermal_epoch'] = dt_thermal_epoch

        wandb.log(log_dict, step=epoch + 1)

        # Write FiLM values to W&B
        if film_output is True:
            film_log = {}
            # Train loop
            for layer_name, vals in film_accum_train.items(): 
                # Concatenate all batches -> [N_total, C]
                gamma_all = torch.cat(vals['gamma'], dim=0)
                beta_all  = torch.cat(vals['beta'],  dim=0)
                film_log[f'film_train/{layer_name}_gamma_mean'] = gamma_all.mean().item()
                film_log[f'film_train/{layer_name}_gamma_std']  = gamma_all.std().item()
                film_log[f'film_train/{layer_name}_beta_mean']  = beta_all.mean().item()
                film_log[f'film_train/{layer_name}_beta_std']   = beta_all.std().item()
            # val loop
            for layer_name, vals in film_accum_val.items(): 
                # Concatenate all batches -> [N_total, C]
                gamma_all = torch.cat(vals['gamma'], dim=0)
                beta_all  = torch.cat(vals['beta'],  dim=0)
                film_log[f'film_val/{layer_name}_gamma_mean'] = gamma_all.mean().item()
                film_log[f'film_val/{layer_name}_gamma_std']  = gamma_all.std().item()
                film_log[f'film_val/{layer_name}_beta_mean']  = beta_all.mean().item()
                film_log[f'film_val/{layer_name}_beta_std']   = beta_all.std().item()
            wandb.log(film_log, step=epoch + 1)

    # Save model weights after last epoch
    checkpoint_out_path = hparams['checkpoint_path'] / hparams['run_name'] / f"full_training.pt"
    torch.save({
        'epoch'     : epoch,
        'model_state_dict'     : model.state_dict(),
        'optimizer' : optimizer.state_dict(),
        'config'    : hparams
    }, checkpoint_out_path)

# ---- Test set -----
    """
    Run test set at the end of training with best model
    """
    test_scores = None
    if test_data is not None:
        state_dict_path = hparams['checkpoint_path'] / hparams['run_name'] / f"checkpoint_best_val.pt"
        state_dict = torch.load(state_dict_path, weights_only = False)
        weights = state_dict['model_state_dict']
        model.load_state_dict(weights)
        test_scores = evaluate(model, test_data, hparams['device'])
        wandb.log(test_scores)

    # Finish W&B after training loop
    wandb.finish()
    # Return test loss for Optuna if available, otherwise val loss
    return test_scores['test/loss_mean'] if test_scores is not None else best_val_loss