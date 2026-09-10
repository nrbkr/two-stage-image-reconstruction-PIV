from pathlib import Path
import sys
sys.path.append("..")
from load_dataset import DespecklingDataset, train_val_dataset
from util import downsample, crop_to_multiple
import pandas as pd
import numpy as np
from skimage import io
from matplotlib import pyplot as plt


# Read pre-saved pandas dataframe with image paths and thermo-data
script_dir = Path(__file__).resolve().parent
df = pd.read_csv(script_dir/ 'df_all_denoised_mdl105.csv')

meta_cols = ['dV_in_[m3/s]',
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
            'T_hot_[K]_gt']

meta_array = df[meta_cols].values.astype(np.float32)
meta_mean = meta_array.mean(axis=0)
meta_std  = meta_array.std(axis=0) + 1e-8

print(df.columns)

train, val, test = train_val_dataset(df)

ds_fac = 1

dataset = DespecklingDataset(
    df,
    meta_cols=meta_cols,
    meta_mean=meta_mean,
    meta_std=meta_std,
    downsample_scale=ds_fac,
    n_slices = 3
)

idx = 1
x, y, meta = dataset[idx]


img_idx = 1

fig, axes = plt.subplots(1, dataset.n_slices, figsize=(4 * dataset.n_slices, 6))

for slice_idx in range(dataset.n_slices):
    idx = img_idx * dataset.n_slices + slice_idx
    x, y, _ = dataset[idx]

    axes[slice_idx].imshow(x[0], cmap='gray', vmin=0, vmax=1)
    axes[slice_idx].set_title(f'Distorted slice {slice_idx}')
    axes[slice_idx].axis('off')

fig.suptitle(f'All slices for image {img_idx}')
plt.tight_layout()
plt.show()


# img_ds = x.squeeze(0).cpu().numpy()
# img_ds_us = downsample(img_ds,1/ds_fac)

# img_raw = crop_to_multiple(io.imread(df['image_path'][df_i]),multiple=32) 
# print(img_raw.shape)
# print(img_ds.shape)
# print(img_ds_us.shape)

# plt.figure(figsize=[12,6])
# plt.subplot(1,3,1)
# plt.imshow(img_raw, cmap = "grey")
# plt.axis("off")
# plt.subplot(1,3,2)
# plt.imshow(img_ds, cmap = "grey")
# plt.axis("off")
# plt.subplot(1,3,3)
# plt.imshow(img_ds_us, cmap = "grey")
# plt.axis("off")
# plt.show()