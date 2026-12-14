import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
import torch
from .train import train_denoiser
from .data_loader.load_dataset import load_train_val_data
from .models.select_model import select_model
import gc
import time
from .util import store_image_tensor_from_model
torch.set_float32_matmul_precision('high')
import wandb
import optuna
from optuna.integration.wandb import WeightsAndBiasesCallback


time.localtime()
start_time = time.time()

gc.collect()
torch.cuda.empty_cache()

FIXED_HPARAMS = {
    ## Model and Training
    'n_val_images': 3,
    'seqs_to_exclude': ["Seq_08"], # Exclude pre-heater case
    ## WANDB and Optuna
    "wand_project": "261204_Github_porting_denoiser",
    "optuna_study": "Github_Denoiser_Optuna",
    "optuna_n_trials": 20,
    "img_paths": project_root / "data" / "03_processed_data_denoiser_training",
}

# Data loader first. Loading (or generating) the cache, and stacking validation images with mask
train_data, val_data = load_train_val_data(FIXED_HPARAMS)

# From here Optuna and wandb:
metric_names_opt = ['score_denoise_dB'] # Order here MUST match the return order in objective()

wandbc = WeightsAndBiasesCallback(
    metric_name = metric_names_opt,
    wandb_kwargs={
        "project": FIXED_HPARAMS["wand_project"],
    },
    as_multirun = True  # Creates a new W&B run for every trial
)

@wandbc.track_in_wandb()
def objective(trial):
    start_time = time.time()
    # Define Hyperparameter Search Space
    OPTUNA_HPARAMS = {
        "batch_size": trial.suggest_int("batch_size", 4, 16, step = 4),
        "norm": trial.suggest_categorical("norm", ["instance", None]),
        "output_activation": trial.suggest_categorical("output_activation", ["tanh", None, "sigmoid"]),
        "main_loss_function": trial.suggest_categorical("main_loss_function", ["SmoothL1"]),
        "num_epochs": trial.suggest_int("num_epochs", 20, 50, step = 10),
        "n_base_channels": trial.suggest_int("n_base_channels", 8, 24, step = 8),
        "activation": trial.suggest_categorical("activation", ["leakyrelu", "gelu", "selu", "silu"]),
        "sample_size_train_ratio": trial.suggest_float("sample_size_train_ratio", 0.25, 1.0, step = 0.25),
    }
    OPTUNA_HPARAMS['samples_per_epoch'] = int(OPTUNA_HPARAMS['sample_size_train_ratio']*len(train_data)) 
    full_hparams = {**FIXED_HPARAMS, **OPTUNA_HPARAMS}
    model = select_model(full_hparams) 
    torch.manual_seed(3)
    
    print(50*"#")
    for i in full_hparams:
        print(f"{i}: {full_hparams[i]}")
    print(50*"#")
        
    # Execute Training
    # Pass the 'trial' object so the training script can use trial.number and trial.report
    denoiser_stats = train_denoiser(model, train_data, val_data, full_hparams, trial)
    score_denoise = denoiser_stats['score_denoise']

    # Writing raw image, mask and denoised image to W&B
    imgs_raw = val_data[:, 0:1, :, :]
    imgs_denoised = store_image_tensor_from_model(model,imgs_raw)
    for i in range(0,imgs_raw.shape[0]):
        img_raw = val_data[i, 0].cpu().numpy()
        mask = val_data[i, 1].cpu().numpy()
        img_denoised = imgs_denoised[i, 0].cpu().numpy()

        wandb.log({f"Raw_Img_{i+1:03d}": wandb.Image(img_raw),
                   f"Mask_{i+1:03d}": wandb.Image(mask),
                   f"Denoised_Img_{i+1:03d}": wandb.Image(img_denoised),
                   })

    wandb.log({"metrics/runtime": time.time() - start_time})
    wandb.log({"metrics/score_denoise": score_denoise})
    return score_denoise


if __name__ == "__main__":
    
    # Create Optuna Study
    study = optuna.create_study(
        study_name = FIXED_HPARAMS["optuna_study"],
        directions = ["maximize"],
        pruner=optuna.pruners.NopPruner(), # No pruner
        sampler=optuna.samplers.TPESampler() 
    )
        
    # Run the Optimisation
    study.optimize(
        objective, 
        n_trials = FIXED_HPARAMS["optuna_n_trials"], 
        callbacks = [wandbc]
    )

    # Post-Optimization: Find the winners
    print(f"Number of finished trials: {len(study.trials)}")

    for t in study.best_trials:
        print(f"Trial {t.number}: SCORE={t.values[0]:.2f}")
        print(f"  Params: {t.params}")
