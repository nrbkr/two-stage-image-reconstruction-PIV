from torch.utils.data import DataLoader, Subset
import torch
import random
from pathlib import Path
from torch.optim import Adam
from .losses import select_loss_function
import time
from .util import calc_mask, normalise_img, calc_denoiser_stats, store_image_from_model, batch_validation_stats, store_image_tensor_from_model 
from skimage import io
import wandb
import gc
import math



def train_denoiser(model, 
                train_dataset, 
                val_dataset, 
                hparams, 
                trial,
                device = 'cuda', 
                activate_val = True,
                ):
    wandb.config.update(hparams)

# Set some defaults 
    if 'lr_start' in hparams:
        lr_start = hparams['lr_start']
    else:
        lr_start = 1e-4

    optimizer = Adam(model.parameters(), lr = lr_start)

    if 'num_workers' in hparams:
        n_workers = hparams['num_workers']
    else:
        n_workers = 0

    if 'activate_val' in hparams:
        activate_val = hparams['activate_val']
    else:
        activate_val = True

    batch_size = hparams['batch_size']
    sample_size_train_ratio = hparams['sample_size_train_ratio']
    num_epochs = hparams['num_epochs']
    main_loss_function = select_loss_function(hparams['main_loss_function'])

    sample_size_train = int(sample_size_train_ratio*len(train_dataset))

    if activate_val: # Get first pass validation stats
        imgs  = val_dataset[:, 0:1, :, :]  # [N,1,H,W]
        masks = val_dataset[:, 1:2, :, :]  # [N,1,H,W]

        with torch.no_grad():
            val_stats_first_pass = batch_validation_stats(imgs, masks)

    print(f"Start training with n_epochs: {num_epochs}")
    print(f"Samples per epoch: {sample_size_train}/{len(train_dataset)}")

    # Initialise rng with fixed seed for reproducibility
    rng_epoch = random.Random(21)
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        # Randomly sample indices
        if sample_size_train_ratio < 1:
            indices_train = rng_epoch.sample(range(len(train_dataset)), sample_size_train)
            train_subset = Subset(train_dataset, indices_train)
        else:
            train_subset = train_dataset
        
        if n_workers > 1: 
            train_loader = DataLoader(train_subset, batch_size = batch_size, shuffle = True, num_workers = n_workers, pin_memory = True, persistent_workers = True)
        else:
            train_loader = DataLoader(train_subset, batch_size = batch_size, shuffle = True, num_workers = n_workers, pin_memory = True)

        model.train()
        running_loss = 0.0

        tl_iter = 1
        for img_a, img_b in train_loader:
            data_start = time.time()
            img_a = img_a.to(device, non_blocking=True)  # input
            img_b = img_b.to(device, non_blocking=True)  # noisy target

            output = model(img_a)
            main_loss = main_loss_function(output, img_b) 
            loss = main_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            tl_iter = tl_iter +1 
            print(f"{tl_iter}/{len(train_loader)} processing time: {time.time() - data_start:.4f} s",end="\r")
        
        avg_loss = running_loss / len(train_loader)
        current_lr = optimizer.param_groups[0]['lr']
        
        if activate_val:
            
            imgs_denoised = store_image_tensor_from_model(model,imgs)

            val_stats_epoch = batch_validation_stats(imgs_denoised, masks)    
            
            val_stats_epoch['sig_preservation'] = val_stats_epoch['mu_signal']/max(val_stats_first_pass['mu_signal'],1e-9)
            val_stats_epoch['sig_error'] = abs(1.0 - val_stats_epoch['sig_preservation'] )
            val_stats_epoch['noise_suppression'] = val_stats_first_pass['sigma_background']/max(val_stats_epoch['sigma_background'],1e-9)
            val_stats_epoch['snr_gain'] = val_stats_epoch['SNR']/max(val_stats_first_pass['SNR'],1e-9)
            val_stats_epoch['snr_dB_gain'] = val_stats_epoch['SNR_dB']/max(val_stats_first_pass['SNR_dB'],1e-9)
            alpha_contrast = 0.5 # Hard-coded. To give SNR more weighting 
            val_stats_epoch['contrast_gain'] = (max(val_stats_epoch['contrast']/max(val_stats_first_pass['contrast'],1e-9),0))**alpha_contrast
            val_stats_epoch['score_denoise'] = math.log(val_stats_epoch['snr_gain'])*val_stats_epoch['sig_preservation']*val_stats_epoch['contrast_gain']            
            val_stats_epoch['score_dB_denoise'] = val_stats_epoch['snr_dB_gain']*val_stats_epoch['sig_preservation']*val_stats_epoch['contrast_gain'] 

            wandb.log({
                "val_metrics/val_epoch": epoch,
                "val_metrics/SNR": val_stats_epoch['SNR'],
                "val_metrics/SNR_map": val_stats_epoch['SNR_map'],
                "val_metrics/SNR_dB": val_stats_epoch['SNR_dB'],
                "val_metrics/sig_preservation_ratio": val_stats_epoch['sig_preservation'],
                "val_metrics/snr_gain": val_stats_epoch['snr_gain'],
                "val_metrics/snr_dB_gain": val_stats_epoch['snr_dB_gain'],
                "val_metrics/contrast": val_stats_epoch['contrast'],
                "val_metrics/contrast_gain": val_stats_epoch['contrast_gain'],
                "val_metrics/signal_Error": val_stats_epoch['sig_error'],
                "val_metrics/noise_supression": val_stats_epoch['noise_suppression'],
                "val_metrics/score_denoiser": val_stats_epoch['score_denoise'],
                "val_metrics/score_dB_denoiser": val_stats_epoch['score_dB_denoise'],
                        })

        script_dir = Path(__file__).parent
        if 'ctrl_img' in hparams:
            fullfile_img2read = script_dir / hparams['ctrl_img']
            ctrl_img = store_image_from_model(model, fullfile_img2read) # This is only to have epoch tracking during training for wandb. No influence on model selection

            # Calculate image metrics of raw image at first pass
            if epoch == 0:
                print("First pass: Calculating stats of raw image...")
                img_init = normalise_img(io.imread(fullfile_img2read))
                mask_init = calc_mask(img_init)
                img_stats_init = calc_denoiser_stats(img_init, mask_init)

            if (epoch % 1 == 0) or (epoch + 1 == num_epochs):
                img_stats = calc_denoiser_stats(ctrl_img, mask_init)

                img_stats['sig_preservation'] = img_stats['mu_signal']/max(img_stats_init['mu_signal'],1e-9)
                img_stats['sig_error'] = abs(1.0 - img_stats['sig_preservation'] )
                img_stats['noise_suppression'] = img_stats_init['sigma_background']/max(img_stats['sigma_background'],1e-9)
                img_stats['snr_gain'] = img_stats['SNR']/max(img_stats_init['SNR'],1e-9)
                img_stats['contrast_gain'] = img_stats['contrast']/max(img_stats_init['contrast'],1e-9)
                img_stats['score_denoise'] = img_stats['snr_gain']*img_stats['sig_preservation'] + img_stats['contrast_gain']
                wandb.log({
                            "epoch": epoch,
                            "metrics_ctrl/SNR": img_stats['SNR'],
                            "metrics_ctrl/sig_preservation_ratio": img_stats['sig_preservation'],
                            "metrics_ctrl/snr_gain": img_stats['snr_gain'],
                            "metrics_ctrl/contrast": img_stats['contrast'],
                            "metrics_ctrl/contrast_gain": img_stats['contrast_gain'],
                            "metrics_ctrl/signal_Error": img_stats['sig_error'],
                            "metrics_ctrl/noise_supression": img_stats['noise_suppression'],
                            "metrics_ctrl/score_denoiser": img_stats['score_denoise'],
                            "losses/train_loss": avg_loss,
                            "timings/epoch_time": epoch_time,
                            "Control_Img": wandb.Image(ctrl_img, caption=f"Epoch {epoch}")
                        })
                del ctrl_img
        else:
            img_stats= {'score_denoise': 0}
        epoch_end_time = time.time()
        epoch_time = epoch_end_time - epoch_start_time  
        if activate_val:
            print(f"Epoch [{epoch+1}/{num_epochs}], time: {epoch_time:.2f} s, sz_tl: {len(train_loader)}, Loss: {avg_loss:.4f}, val_denoise_score: {val_stats_epoch['score_denoise']:.2f}, lr = {current_lr}")
        
        else:
            print(f"Epoch [{epoch+1}/{num_epochs}], time: {epoch_time:.2f} s, sz_tl: {len(train_loader)}, Loss: {avg_loss:.4f}, lr = {current_lr}")
        
        wandb.log({
            "epoch": epoch,
            "losses/train_loss": avg_loss,
            "timings/epoch_time": epoch_time,
                })

    # Save model weight at last epoch locally and to w&b
    model_weights_dir  = script_dir / "model_weights/01_dataset_processed/wandb_checkpoints"
    if not model_weights_dir.exists():
        model_weights_dir.mkdir()
    
    trial_id = trial.number
    mdl_path = f"{model_weights_dir}/trial_{trial_id}.pth"
    print(f"Saving {mdl_path}")
    torch.save(model.state_dict(), mdl_path)
    wandb.save(mdl_path)
    trial.set_user_attr("model_path", mdl_path) # For optuna to know where the weights live

    # Clear CUDA
    del model, optimizer, train_loader
    gc.collect()           # Clear System RAM
    torch.cuda.empty_cache() # Clear GPU VRAM

    if activate_val:
        return val_stats_epoch
    elif ctrl_img: # Returns values from a single image
        return img_stats
    else:
        return 0
