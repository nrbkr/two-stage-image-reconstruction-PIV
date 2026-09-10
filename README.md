Code availability for the paper:
"Thermodynamically Conditioned Deep Learning Framework for Thermo-Optical Distortion Correction in Micro-PIV of Turbulent Supercritical Flows." 
by N. Krauss, J. Calafell, L. Jofre (all UPC Barcelona)
Submitted to Optics & Laser Technology, 2026.

###################################################################################################################

Requirements:
- Access to a CUDA-compatible GPU with at least 16GB RAM (ideally more)
- Ideally a Weights & Biases account (https://wandb.ai) for experiment tracking. Alternatively, the scripts need to be modified for e.g. tensorboard (or others).
 
 
Instructions to get started:
1. Create a virtual environment using virtualenv:
	python3.10 -m virtualenv .venv
2. Activate the environment:
	source .venv/bin/activate
3. The required Python packages are specified in pyproject.toml and will be installed automatically. Install the project and its dependencies:
	 pip install -e .
4. Download the dataset from the paper: 
"N. Krauss, E. Hurtan, J. Calafell, L. Jofre, Experimental dataset of ground-truth-paired micro-PIV images in variable density supercritical CO2, Scientific Data (2026)"
with the DOI: 10.1038/s41597-026-07973-y. Or directly from the figshare directory with the DOI: 10.6084/m9.figshare.31167913
5. The download should contain 3 subdirectories, labelled as "01_raw_data", "02_processed_data", and "03_additional_data". Depending on the training strategy and intentions of the user, only the folder "02_processed_data" is required and should be stored within the repository under the following structure:
TwoStage_Image_Reconstruction/data/IMG_Sequences_dataset/02_processed_data
With that the denoising can start.
6. To train the denoiser run:
	python -m denoiser.main_denoiser_optuna_training.
7. To skip the training step, the model weights in the directory TwoStage_Image_Reconstruction/denoiser/model_weights_denoiser of trial105 can be used. With that, the inference script
	python -m denoiser.main_inference
can be used directly. This script will save the denoised images in the path specified in the header of the script.
8. To train the despeckler, first a ground-truth descriptor file needs to be created. This can be done by running the stand-alone script TwoStage_Image_Reconstruction/despeckler/data_loader/GT_descriptor.py
9. In a similar fashion, to train the despeckler set up the header and run:
	python -m despeckler.main_despeckler
10. Running the inference script in the despeckler directory produces an example plot of the full pipeline. The script can be run by:
	python -m despeckler.main_inference

