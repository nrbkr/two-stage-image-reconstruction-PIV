import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
import random
from torch.utils.data import Dataset, ConcatDataset
import torch
from torchvision import transforms
from itertools import combinations
from ..util import normalise_img, calc_mask
from skimage import io
import numpy as np


def load_train_val_data(hparams, img_paths = None, print_n_pairs = True):
    """
    Input is hparams dict
    The function first excludes the data from the dataset, if option is selected.
    It then randomly selects n_val_images operating points (one scene) for validation based on the dict entry hparams['n_val_images'].
    --> Two arrays with image paths, one for the training paths and one for the validation paths
    The train dataset train_data is constructed within this function and contains only the images [n_train, 1, H, W]. 
    The validation dataset is constructed externally in the val_data_to_tensor function and contains val images & masks [n_train, 2, H, W]
    Output is train_data and val_data
    """

    # Define default options for empty hparams
    if not 'dataset_option' in hparams:
        hparams['dataset_option'] = "patch"
    if not 'patch_size' in hparams:
        hparams['patch_size'] = 128
    if not 'n_val_images' in hparams:
        hparams['n_val_images'] = 4

    # Define image path of dataset
    if 'img_paths' in hparams:
        img_paths = hparams['img_paths']
    else:
        img_paths = project_root.parent / "data" / "IMG_Sequences_dataset" / "02_processed_data"

    if 'seqs_to_exclude' in hparams:
        seqs_to_exclude = hparams['seqs_to_exclude']
    else:
        seqs_to_exclude = []

    print("Project root directory:", project_root)
    print("Image path directory:", img_paths)    
    
    # Get all operating points and split into train/val set    
    seq_paths = sorted([p for p in img_paths.iterdir() if p.is_dir()])    
    operating_points = []
    op_exc = []
    for seq_path in seq_paths:
        op_path = sorted([p for p in seq_path.iterdir() if p.is_dir()])  
        for op in op_path:
            if "OP_" in op.name:
                if seq_path.name not in seqs_to_exclude:
                    operating_points.append(op)
                else:
                    op_exc.append(op)

    print(f"OP_train_val: {len(operating_points)}... OP_exc: {len(op_exc)} --> {len(op_exc)/(len(op_exc) + len(operating_points))*100:.2f}%")
    print(f"Val ratio: {hparams['n_val_images']}/{len(operating_points)} --> {hparams['n_val_images']/len(operating_points)*100:.2f}%")

    # Split into train/val set
    rng_val_path = random.Random(42)
    idx_val_paths = set(rng_val_path.sample(range(len(operating_points)), hparams['n_val_images']))

    val_paths = []
    train_paths = []

    for i, path in enumerate(operating_points):
        if i in idx_val_paths:
            val_paths.append(path)
        else:
            train_paths.append(path)

    train_data = []
    
    for train_path in train_paths:
        if hparams['dataset_option'] == "patch":
            # Non-cache option exists, but that will take ages and is not recommended! First round of building the cahe will take a while, but then it is fast to load the data.
            train_data = ConcatDataset([train_data, PatchNoise2NoiseDataset_cache(train_path, 
                                                                                    use_cache = True, 
                                                                                    overwrite_cache = False, 
                                                                                    patch_size = hparams['patch_size']
                                                                                    )])
        elif hparams['dataset_option'] == "full": # try to avoid as this will blow up the GPU, but keep capability
            train_data = ConcatDataset([train_data,AllPairsNoise2NoiseDataset(train_path)])
    
    val_data = val_data_to_tensor(val_paths)   
    if print_n_pairs:
        print("Total number of image pairs:", len(train_data))
    
    return train_data, val_data


def val_data_to_tensor(val_file_paths, n_images_in_scene = 20):
    """
    Input is an array containing the paths of the validation images operating points. 
    Each operating point (one scene) contains n_images_in_scene. The function selects randomly one image per scene and
    computes a mask based on blob detection to differentiate between signal and background for each selected image. 
    
    The output is a torch tensor with the shape [N, C, H, W]
    N: Number of images
    C: 2 channels, 1st element is the image itself and 2nd is the corresponding mask
    H, W: pixels of the mask/image  
    """
    # Fetch random index from previously determined random path --> Different seed required
    rng_val_images = random.Random(17)
    idx_val_imgs = [rng_val_images.randrange(1, n_images_in_scene) for _ in range(len(val_file_paths))]
    
    samples = []
    
    print(f"\nValidation image stacking of {len(val_file_paths)} images...")
    for idx_path, idx_img in enumerate(idx_val_imgs):
        path_tmp = val_file_paths[idx_path]
        imgs = sorted(path_tmp.glob("*.tif"))
        # img_tmp = imgs[idx_img]
        print(imgs[idx_img])
        img_np = normalise_img(io.imread(imgs[idx_img]))   # [H, W]
        mask_np = calc_mask(img_np)               # [H, W]

        img_np  = img_np.astype(np.float32)
        mask_np = mask_np.astype(np.float32)

        # stack image + mask along channel dimension
        stacked_np = np.stack([img_np, mask_np], axis=0)  # [2, H, W]

        stacked_t = torch.from_numpy(stacked_np)  # tensor [2, H, W]
        samples.append(stacked_t)

    val_data = torch.stack(samples)  # [N, 2, H, W]

    return val_data

class PatchNoise2NoiseDataset_cache(Dataset):
    def __init__(self, 
                 root_dir,
                 cache_dir = None,
                 use_cache = True,
                 overwrite_cache = False,
                 patch_size = 128, 
                 num_patches = 10, 
                 transform = None,
                 dtype = torch.float32):
        
        self.root_dir = Path(root_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else self.root_dir / "cache_out"
        self.use_cache = use_cache
        self.patch_size = patch_size    
        self.num_patches = num_patches
        self.transform = transform or transforms.ToTensor()
        self.dtype = dtype
        self.overwrite_cache = overwrite_cache
        self.cached_paths = []
        self.pairs = []

        if self.use_cache and self.cache_dir and self._check_cache_exists() and not self.overwrite_cache:
            # Load list of cached .pt files
            # print("Load from cache...")
            self.cached_paths = sorted(self.cache_dir.glob("*.pt"))
        else:
            # Builds cache if it is not available --> Takes time and memory!
            print("No cache available... Building")
            self._build_pairs()
            if self.use_cache and self.cache_dir:
                self._cache_patches()

    def _check_cache_exists(self):
        return self.cache_dir.exists() and any(self.cache_dir.glob("*.pt"))

    def _build_pairs(self):

        images = sorted(self.root_dir.glob("*.tif"))
        if len(images) >= 2:
            tmp = len(self.pairs)
            self.pairs.extend(list(combinations(images, 2)))
            print(f"{self.root_dir} -> Pairs added: {len(self.pairs) - tmp}")


    def _cache_patches(self):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        total = len(self.pairs) * self.num_patches

        print(f"Caching {total} patch pairs...")
        i = 0
        for pair_idx, (path1, path2) in enumerate(self.pairs):
            img1 = normalise_img(io.imread(path1))
            img2 = normalise_img(io.imread(path2))

            h, w = img1.shape[-2:]
            for j in range(self.num_patches):
                top = random.randint(0, h - self.patch_size)
                left = random.randint(0, w - self.patch_size)

                patch1 = img1[top:top + self.patch_size, left:left + self.patch_size]
                patch2 = img2[top:top + self.patch_size, left:left + self.patch_size]

                patch1 = self.transform(patch1).to(self.dtype)
                patch2 = self.transform(patch2).to(self.dtype)

                file_path = self.cache_dir / f"pair_{i:08d}.pt"
                torch.save((patch1, patch2), file_path)
                self.cached_paths.append(file_path)
                
                print(f"...{(i+1)/total*100:.2f}%  [{i+1}/{total}] Saved {file_path}", end="\r",flush=True)
                i += 1

        print(f"Finished caching {i} patch pairs.")

    def __len__(self):
        return len(self.cached_paths) if self.use_cache else len(self.pairs) * self.num_patches

    def __getitem__(self, idx):
        if self.use_cache:
            with open(self.cached_paths[idx], 'rb') as f:
                patch1, patch2 = torch.load(f, map_location='cpu', weights_only=False)
            return patch1, patch2

        else:
            # On-the-fly generation which takes much longer due to CPU-GPU interaction
            pair_idx = idx // self.num_patches
            patch_idx = idx % self.num_patches

            path1, path2 = self.pairs[pair_idx]
            img1 = normalise_img(io.imread(path1))
            img2 = normalise_img(io.imread(path2))

            h, w = img1.shape[-2:]
            top = random.randint(0, h - self.patch_size)
            left = random.randint(0, w - self.patch_size)

            patch1 = img1[top:top + self.patch_size, left:left + self.patch_size]
            patch2 = img2[top:top + self.patch_size, left:left + self.patch_size]

            patch1 = self.transform(patch1).to(self.dtype)
            patch2 = self.transform(patch2).to(self.dtype)

            return patch1, patch2


class AllPairsNoise2NoiseDataset(Dataset):
    def __init__(self, root_dir, 
                 file_ext = "*tif", 
                 transform=None,
                 max_pairs=None,
                 ):
        
        self.transform = transform or transforms.ToTensor()
        self.pairs = []

        # Traverse scenes
        root_dir = Path(root_dir)
        for scene_path in root_dir.iterdir():
            
            if scene_path.is_dir():
                images = sorted(scene_path.glob(file_ext))
                print(f"{len(images)} images found in {scene_path}")
                if len(images) >= 2:
                    self.pairs.extend(list(combinations(images, 2)))

        # Limit number of pairs randomly
        if max_pairs is not None and max_pairs < len(self.pairs):
            self.pairs = random.sample(self.pairs, max_pairs)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        path1, path2 = self.pairs[idx]
        
        img1 = normalise_img(io.imread(path1))
        img2 = normalise_img(io.imread(path2))

        # To tensor
        img1 = self.transform(img1) 
        img2 = self.transform(img2)

        return img1, img2