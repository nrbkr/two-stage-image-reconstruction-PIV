from pathlib import Path
from .util import check_outdir, normalise_img, store_image_from_model
from .models.select_model import load_model_from_json
from skimage import io
import numpy as np
import shutil

script_path = Path(__file__).resolve()
script_dir = script_path.parent
model_path = script_dir / "model_weights_denoiser" / "hparams_trial105.json"
imgs_path =  script_dir.parent / "data" / "IMG_Sequences_dataset" / "02_processed_data"
output_path = script_dir.parent / "data" / "IMG_Sequences_dataset" /  "99_denoised_mdl105"
model_105 = load_model_from_json(model_path)

print(imgs_path)
# Loop to denoise all images from dataset and save them (sequence by sequence and OP by OP):
seq_paths = sorted([p for p in imgs_path.iterdir() if p.is_dir()]) 
for seq_path in seq_paths:
    seq_num = int(seq_path.name.split("_")[1])
    op_path = sorted([p for p in seq_path.iterdir() if p.is_dir()]) 
    for op in op_path:
        if "OP_" in op.name:
            op_num = int(op.name.split("_")[1])
            imgs_tmp = sorted([p for p in op.iterdir() if not p.is_dir() and p.suffix == ".tif"])
            csv_file_img = sorted([p for p in op.iterdir() if not p.is_dir() and p.suffix == ".csv"])

            output_path_tmp = output_path / seq_path.name / op.name
            check_outdir(output_path_tmp)

            if len(csv_file_img) == 1:
                print(csv_file_img[0].name)
                # Copy csv file to denoised directory
                shutil.copyfile(csv_file_img[0], output_path_tmp/ csv_file_img[0].name)
            else:
                print(f"csv img mismatch: {len(csv_file_img)}")
            

            for img_i in imgs_tmp:
                img_raw_tmp = normalise_img(io.imread(img_i))
                img_denoised_tmp = store_image_from_model(model_105, img_raw_tmp)
                # Save current image
                out_img_tmp = output_path_tmp / img_i.name
                print(f"Processing {img_i.name}")
                
                #scale to 16-bit and blacken BG
                img_denoised_tmp = (img_denoised_tmp - np.min(img_denoised_tmp))/(1 - np.min(img_denoised_tmp))
                img_denoised_tmp = np.uint16(img_denoised_tmp*(2**16-1))
                io.imsave(out_img_tmp, img_denoised_tmp)