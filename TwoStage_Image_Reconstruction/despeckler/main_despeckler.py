import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))
import pandas as pd
import torch
import numpy as np
from .train import train
from .data_loader.load_dataset import build_datasets, warmup_cache
import wandb
import optuna
import gc

gc.collect()
torch.cuda.empty_cache()

# Define setup
FIXED_HPARAMS = {
    # WANDB and Optuna
    'wandb_project'    : '260907_github_despeckler',
    "optuna_study"     : "Github_Denoiser_Optuna",
    "optuna_n_trials"  : 20,
    # Study
    'run_mode'         : 'single',      # single or study
    'checkpoint_path'  : project_root / 'model_weights' / '00_checkpoints_arbitrary', # path to save model weights
    'film_output'      : True,
    # Model
    'down'             : 'conv',
    'up'               : 'tconv',
    'norm'             : 'instance',
    'activation'       : 'silu',
    'film_enc'         : True,  
    'film_dec'         : True,
    # Data
    'df_path'          : project_root / 'data_loader' / 'df_all_denoised_mdl105.csv', # path for GT descriptor
    'cache_dir'        : project_root.parent / 'data' / 'IMG_Sequences_dataset' / '_cache',   # set to None to disable caching
    'meta_cols'        : ['dV_in_[m3/s]',
                            'P_1_[Pa]',
                            'P_2_[Pa]',
                            'T_1_[K]',
                            'T_2_[K]',
                            'T_cold_[K]',
                            'T_hot_[K]',
                            'dV_in_[m3/s]_gt',
                            'P_1_[Pa]_gt',
                            'P_2_[Pa]_gt',
                            'T_1_[K]_gt',
                            'T_2_[K]_gt',
                            'T_cold_[K]_gt',
                            'T_hot_[K]_gt'],
    'val_split'        : 0.2,
    'test_split'       : 0.1,
    'downsample_scale' : 1.0,       # To reduce GPU memory usage, downsample the images by this factor. 1.0 means no downsampling
    'n_slices'         : 1,         # Slicing, like patching, possible to make it run on smaller GPUs. n_slices = 1 means training on the full frame
    'odd_even'         : 'even',    # Only take images from the 1st/2nd exposure (odd/even). Set to None to take all images
    'seqs2exclude'     : [8,10],
    # Training
    'n_epochs'         : 100,
    'batch_size'       : 4, 
    'loss_function'   : 'SSIMLoss_L2',
    'lr_start'         : 1e-3,
    'device'           : 'cuda' if torch.cuda.is_available() else 'cpu',
    'viz_img_path'     : project_root.parent / 'data' / 'IMG_Sequences_dataset' / '99_denoised_mdl105' / 'Seq_04' / 'OP_05' / 'Seq04_OP05_img002.tif', # Visualisation for WANDB output. Set to None to disable visualisation
}

# Fixed when run_mode = 'single', sampled by Optuna when run_mode = 'study'
SINGLE_HPARAMS = {
    'run_name' : f'SSIM_L2_Full_FiLM',  
    'n_base_channels' : 12,
}

# add image path and meta-data of test image for wandb visualisation output:
if 'viz_img_path' in FIXED_HPARAMS:
    print("Get meta-data of control image")
    df_tmp = pd.read_csv(FIXED_HPARAMS['df_path'])
    print(df_tmp[df_tmp['image_path'].astype(str) == str(FIXED_HPARAMS['viz_img_path'])])
    viz_meta = df_tmp[df_tmp['image_path'].astype(str) == str(FIXED_HPARAMS['viz_img_path'])][FIXED_HPARAMS['meta_cols']].iloc[0].values.astype(np.float32)
    FIXED_HPARAMS = {**FIXED_HPARAMS, 
                     'viz_meta': viz_meta}

# Define hyperparameter search space for Optuna
def _sample_hparams(trial):
    return {
        # 'lr_start'          : trial.suggest_categorical('lr_start', [1e-4, 1e-3, 1e-2]),
        # 'loss_function'       : trial.suggest_categorical('loss_function', ['SimilarityLossDiff','SSIMLoss_L1','SSIMLoss_L2']),
        'n_base_channels'    : trial.suggest_categorical('n_base_channels', [8, 12, 16]),
        # 'activation'        : trial.suggest_categorical('activation', ['selu', 'leakyrelu', 'gelu', 'silu']),
        # 'film_enc'          : trial.suggest_categorical('film_enc',   [True, False]),
        # 'film_dec'          : trial.suggest_categorical('film_dec',   [True, False]),
        # 'odd_even'          : trial.suggest_categorical('odd_even', ['even', 'odd', None]),
    }


def _run_trial(hparams, train_data, val_data, test_data, run_name):
    """
    Initialises a W&B run, calls train(), closes the run.
    Returns best_val_loss.
    """
    trial_config = {
        **hparams,
        'wandb_run_name' : run_name,
    }

    run = wandb.init(
        project = hparams['wandb_project'],
        name    = run_name,
        config  = hparams,
        group   = hparams['run_mode'],   # 'single' or 'study' in W&B
        reinit  = True
    )
    try:
        opt_loss = train(trial_config, train_data, val_data, test_data)
        if hparams['run_mode'] == 'single':
            wandb.log(opt_loss)
    finally:
        run.finish()

    return opt_loss

def run_single(hparams, train_data, val_data, test_data):
    
    print("Running single trial...")
    Path(hparams['checkpoint_path']).mkdir(exist_ok=True)

    _run_trial(hparams, train_data, val_data, test_data, run_name = hparams['run_name'])

def run_study(hparams, train_data, val_data, test_data):
    print("Running Optuna study...")
    # Path('checkpoints').mkdir(exist_ok=True)

    def objective(trial):
        hparams_opt = _sample_hparams(trial)
        print(100*"#")
        print(f"Trial {trial.number} with hparams:")
        print(hparams_opt)
        hparams_in = {**hparams, 
                      **hparams_opt,
                      'run_name' : f'nb_sweep_{trial.number}'}
        return _run_trial(hparams_in, train_data, val_data, test_data, run_name = hparams_in['run_name']) # Optimises for best_val_loss

    study = optuna.create_study(
        direction      = 'minimize',
        study_name = FIXED_HPARAMS["optuna_study"],
    )
    
    
    study.optimize(objective, n_trials = FIXED_HPARAMS["optuna_n_trials"], n_jobs=1)

    print(f"\nBest trial : {study.best_trial.number}")
    print(f"Best val loss: {study.best_trial.value:.4f}")
    print("Best hparams:")
    for k, v in study.best_trial.params.items():
        print(f"  {k}: {v}")

if __name__ == '__main__':

    # Warm cache once before any trial starts. Loading images from cache will save roughly 50% time per epoch
    warmup_cache(FIXED_HPARAMS)

    # Build datasets once — shared across all trials
    train_data, val_data, test_data, meta_train_dict = build_datasets(FIXED_HPARAMS)
    print(f"Train set length: {len(train_data)}")
    print(f"Val set length: {len(val_data)}")
    print(f"Test set length: {len(test_data)}")
    FIXED_HPARAMS = {**FIXED_HPARAMS, **meta_train_dict}
    mode = FIXED_HPARAMS['run_mode']

    if mode == 'single':        
        hparams_in = {**FIXED_HPARAMS, **SINGLE_HPARAMS}
        if 'run_name' not in hparams_in:
            hparams_in['run_name'] = 'single_trial_' + wandb.util.generate_id()
        else:
            hparams_in['run_name'] = hparams_in['run_name'] 
        run_single(hparams_in, train_data, val_data, test_data)
    elif mode == 'study':
        run_study(FIXED_HPARAMS, train_data, val_data, test_data)
