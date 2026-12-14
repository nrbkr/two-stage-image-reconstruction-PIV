import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
import pandas as pd
import hashlib
import torch
from torch.utils.data import Dataset
import numpy as np
from skimage import io
from ..util import downsample, normalise_img, slice_img, crop_to_multiple
from sklearn.model_selection import train_test_split
import tempfile

def _cache_key(path: str, downsample_scale: float, multiple: int,
               n_slices: int, slice_idx: int) -> str:
    """
    Generates a unique filename for a cached tensor based on the source path
    and preprocessing parameters. If any of these change, the key changes
    and the image is reprocessed.
    """
    raw = f"{path}__ds{downsample_scale}__m{multiple}__ns{n_slices}__si{slice_idx}"
    return hashlib.md5(raw.encode()).hexdigest() + ".pt"

class DespecklingDataset(Dataset):
    """
    Requires pandas dataframe and list of columns (meta cols) as input
    Returns dataset.
    On first run, preprocessed tensors are written to cache_dir.
    On subsequent runs, tensors are loaded directly from cache.
    """
    def __init__(self, df, meta_cols, 
                 meta_mean = None, 
                 meta_std = None,
                 downsample_scale = 1.0, 
                 multiple = 16,
                 cache_dir = None,
                 n_slices = 1,
                 ):
        
        self.df = df.reset_index(drop=True)
        self.meta_cols = meta_cols
        self.downsample_scale = downsample_scale
        self.multiple = multiple
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.n_slices         = n_slices

        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Precompute normalisation tensors
        if meta_mean is not None and meta_std is not None:
            self.meta_mean = torch.tensor(meta_mean, dtype=torch.float32)
            self.meta_std  = torch.tensor(meta_std, dtype=torch.float32)
        else:
            self.meta_mean = None
            self.meta_std = None

    def __len__(self):
        return len(self.df) * self.n_slices

    def _load_image(self, path: str, slice_idx: int) -> torch.Tensor:
        """
        Loads and preprocesses a single image, reading from cache if available
        and writing to cache on first load.
        Functionalty to divide image in slices added. This avoids the need for downsampling to overcome RAM contraints
        """
        if self.cache_dir is not None:
            cache_path = self.cache_dir / _cache_key(
                path, self.downsample_scale, self.multiple, self.n_slices, slice_idx)

            if cache_path.exists():
                return torch.load(cache_path, weights_only=True)
            
            # Not cached yet — preprocess and save
            tensor = self._preprocess(path, slice_idx)

            # Atomic write to allow for multiple workers/parallel trials
            tmp = tempfile.NamedTemporaryFile(
                delete=False, suffix='.pt', dir=self.cache_dir
            )
            try:
                torch.save(tensor, tmp.name)
                tmp.close()
                Path(tmp.name).rename(cache_path)
            except Exception:
                tmp.close()
                Path(tmp.name).unlink(missing_ok=True)
                raise

            return tensor
        # Pre-process and return without saving to cache
        return self._preprocess(path, slice_idx)

    def _preprocess(self, path: str, slice_idx: int) -> torch.Tensor:
        """
        Pipeline is
        1. load raw image
        2. normalise to [0,1] for torch
        3. slicing (optional)
        4. crop to multiple of 16 (for UNet)
        5. downsample (optional)
        """
        img = io.imread(path)               # [H, W] numpy

        img = normalise_img(img)            # [H, W] numpy
        img = slice_img(img, slice_idx, self.n_slices)   # [H, slice_w] numpy
        img = crop_to_multiple(img, self.multiple)        # [H, slice_w'] numpy
        img = downsample(img, self.downsample_scale, self.multiple)  # numpy

        return torch.from_numpy(img).unsqueeze(0)   # [1, H, W]

    def __getitem__(self, idx):
        img_idx = idx // self.n_slices
        slice_idx = idx % self.n_slices

        row = self.df.iloc[img_idx]
        x   = self._load_image(row["image_path"], slice_idx)
        y   = self._load_image(row["gt_path"],    slice_idx)
        meta = torch.tensor(
            row[self.meta_cols].values.astype(np.float32)
        )

        # Normalise metadata
        if self.meta_mean is not None:
            meta = (meta - self.meta_mean) / self.meta_std
        return x, y, meta # returns image, gt and meta-data tensors


def train_val_dataset(df_in, val_split = None, test_split = None, test_seqs = None, seqs2exclude = None, odd_even = None):
    """
    First excludes specified sequences from dataframe.
    Then excludes test sequences from the dataframe, and splits the remainder
    into train and validation sets.
    Functionality to only select odd or even images.
    Returns train_df, val_df, test_df.
    """
    if seqs2exclude is not None:
        mask_seqs = df_in["seq_num"].isin(seqs2exclude)
        df_in = df_in[~mask_seqs] 
        print(f"Excluding sequences {seqs2exclude} from training/validation set.")

    if test_seqs is None:
        df_test = None
        df_train_val = df_in
    else:
        mask_test_seqs = df_in["seq_num"].isin(test_seqs)
        df_test = df_in[mask_test_seqs] 
        df_train_val = df_in[~mask_test_seqs] 
        print(f"Excluding test sequences {test_seqs} from training/validation set.")

    if odd_even is not None:
        if odd_even == 'odd':
            mask_odd_even = df_in["odd_even"].isin([1])
            print("Selecting only odd images for training/validation/test set.")
        elif odd_even == 'even':
            mask_odd_even = df_in["odd_even"].isin([2])
            print("Selecting only even images for training/validation/test set.")
        df_train_val = df_train_val[mask_odd_even]
        if df_test is not None:
            df_test = df_test[mask_odd_even]

    print(f"Len of df_train_val: {len(df_train_val)}. Len of df_test: {len(df_test) if df_test is not None else 'N/A'}")
    if test_split is not None:
        df_train_val, df_test_split = train_test_split(
            df_train_val,
            test_size = test_split,
            random_state = 42,
            shuffle = True
        )
        # Joining manual test df with split test df (if test_seqs is not None)
        df_test = pd.concat([df_test, df_test_split], ignore_index=True) if df_test is not None else df_test_split

    print(f"Len of df_train_val: {len(df_train_val)}. Len of df_test: {len(df_test) if df_test is not None else 'N/A'}")
    if val_split is not None:
        df_train, df_val = train_test_split(
            df_train_val,
            test_size = val_split,
            random_state = 42,
            shuffle = True
        )
    else:
        df_train = df_train_val
        df_val = None
    
    return df_train, df_val, df_test

def train_val_dataset_op_level(df_in, val_split = None, test_split = None,
                      test_seqs=None, seqs2exclude=None, odd_even=None):

    if seqs2exclude is not None:
        mask_seqs = df_in["seq_num"].isin(seqs2exclude)
        df_in     = df_in[~mask_seqs]
        print(f"Excluding sequences {seqs2exclude} from training/validation set.")
        
    if odd_even is not None:
        if odd_even == 'odd':
            mask_odd_even = df_in["odd_even"].isin([1])
            print("Selecting only odd images for training/validation/test set.")
        elif odd_even == 'even':
            mask_odd_even = df_in["odd_even"].isin([2])
            print("Selecting only even images for training/validation/test set.")
        df_in = df_in[mask_odd_even]
        # if df_test is not None:
        #     df_test = df_test[mask_odd_even]
            
    # --- Stage 1: Sequence-level test split 
    if test_seqs is None:
        df_test = None
    else:
        mask_test_seqs = df_in["seq_num"].isin(test_seqs)
        df_test = df_in[mask_test_seqs] 
        df_in = df_in[~mask_test_seqs] 
        print(f"Excluding test sequences {test_seqs} from training/validation set.")

    # Build list of all unique (seq_num, op_num) combinations
    
    
    # new grouping by seq and op_batch --> Added after review!
    all_ops = (df_in.groupby(['seq_num', 'batch_num'])
                    .size()
                    .reset_index()
                    .drop(columns=0))
    print(len(all_ops), "unique OPs in training/validation set after sequence-level exclusions.")

    # --- Stage 2: OP_group-level test split ---
    if test_split is not None and test_split > 0.0:
        train_val_ops, test_ops_df = train_test_split(
            all_ops,
            test_size    = test_split,
            random_state = 42,
            # stratify     = all_ops['seq_num']
        )
        
        # test_keys = set(zip(test_ops_df['seq_num'], test_ops_df['op_num']))
        test_keys = set(zip(test_ops_df['seq_num'], test_ops_df['batch_num']))
        mask_op_test = df_in.apply(
            lambda row: (row['seq_num'], row['batch_num']) in test_keys, axis=1
        )
        df_op_test = df_in[mask_op_test]
        df_in      = df_in[~mask_op_test]

        # Merge with sequence-level test set if present
        df_test = pd.concat([df_test, df_op_test]) if df_test is not None else df_op_test
        print(f"OP-level test split: {len(test_ops_df)} OPs held out "
              f"({len(df_op_test)} images)")
    else:
        train_val_ops = all_ops

    # --- Stage 3: OP-level val split ---
    if val_split is not None and val_split > 0.0:
        train_ops, val_ops_df = train_test_split(
            train_val_ops,
            test_size    = val_split,
            random_state = 42,
            # stratify     = train_val_ops['seq_num']
        )
        val_keys  = set(zip(val_ops_df['seq_num'], val_ops_df['batch_num']))
        mask_val  = df_in.apply(
            lambda row: (row['seq_num'], row['batch_num']) in val_keys, axis=1
        )
        df_val   = df_in[mask_val]
        df_train = df_in[~mask_val]
        print(f"OP-level val split: {len(val_ops_df)} OPs held out "
              f"({len(df_val)} images val, {len(df_train)} images train)")
    else:
        df_train = df_in
        df_val   = None

    # Summary
    print(f"\nSplit summary:")
    print(f"  train: {len(df_train)} images across {len(train_ops)} OPs")
    print(f"  val:   {len(df_val)}   images across {len(val_ops_df)} OPs")
    if df_test is not None:
        print(f"  test:  {len(df_test)}  images")

    return df_train, df_val, df_test

def shuffle_pair_metadata(df, meta_cols, seed=42, print_pairs = False):
    """
    Shuffle complete target + ground-truth metadata vectors
    between image pairs.

    Each row retains its image data and receives the complete
    metadata vector from another randomly selected row.

    The permutation is fixed for the given seed.
    """

    if df is None or len(df) == 0:
        return df

    df_out = df.copy()
    rng = np.random.default_rng(seed)

    n = len(df_out)

    if n < 2:
        raise ValueError("At least two image pairs are required.")

    # Generate a random permutation without fixed points
    indices = np.arange(n)

    while True:
        donor_indices = rng.permutation(n)
        if not np.any(donor_indices == indices):
            break

    # Store original sequence/operating-point information
    original_seq = df_out['seq_num'].to_numpy(copy=True)
    original_op = df_out['op_num'].to_numpy(copy=True)

    # Transfer the complete metadata vector from donor rows
    shuffled_metadata = (
        df_out.iloc[donor_indices][meta_cols].to_numpy(copy=True)
    )

    df_out.loc[:, meta_cols] = shuffled_metadata
    
    # Print original and shuffled seq_op assignments
    if print_pairs:
        print("\nMetadata shuffling summary:")
        print("-" * 60)

        for i in range(n):
            print(
                f"Pair {i}: "
                f"original seq_op = {original_seq[i]}_{original_op[i]}, "
                f"metadata source seq_op = {original_seq[donor_indices[i]]}_{original_op[donor_indices[i]]}"
            )

    print("-" * 60)

    return df_out


def build_datasets(hparams):
    """
    
    """
    df = pd.read_csv(hparams['df_path'])
    if 'test_seqs' not in hparams:
        hparams['test_seqs'] = None
    if 'test_split' not in hparams:
        hparams['test_split'] = None
    if 'seqs2exclude' not in hparams:
        hparams['seqs2exclude'] = None
    if 'odd_even' not in hparams:
        hparams['odd_even'] = None
    if 'n_slices' not in hparams:
        hparams['n_slices'] = 1
    if 'downsample_scale' not in hparams:
        hparams['downsample_scale'] = 1
        
    df_train, df_val, df_test = train_val_dataset_op_level(
        df,
        val_split = hparams['val_split'],
        test_split = hparams['test_split'],
        test_seqs = hparams['test_seqs'],
        seqs2exclude = hparams['seqs2exclude'],
        odd_even = hparams['odd_even'] 
    )
    
# Shuffle metadata if requested
    if hparams.get('shuffle_meta', False):

        print("Applying shuffled metadata...")
        df_train = shuffle_pair_metadata(
            df_train, hparams['meta_cols'], seed=101
        )
        if df_val is not None:
            df_val = shuffle_pair_metadata(
                df_val, hparams['meta_cols'], seed=202
            )
        if df_test is not None:
            df_test = shuffle_pair_metadata(
                df_test, hparams['meta_cols'], seed=303
            )
        
        # Compute statistics on meta_data
        meta_array_train = df_train[hparams['meta_cols']].values.astype(np.float32)
        meta_mean_train = meta_array_train.mean(axis=0)
        meta_std_train  = meta_array_train.std(axis=0) + 1e-8

        meta_train_dict = {'meta_mean': meta_mean_train,
                            'meta_std' : meta_std_train}
    
    # --------------------------------------------------
    # Construct datasets
    # --------------------------------------------------
    train_data = DespecklingDataset(df_train, meta_cols = hparams['meta_cols'], 
                                    meta_mean = meta_mean_train, 
                                    meta_std = meta_std_train, 
                                    downsample_scale = hparams['downsample_scale'],
                                    cache_dir = hparams['cache_dir'],
                                    n_slices=hparams['n_slices'] )
    val_data = DespecklingDataset(df_val, meta_cols = hparams['meta_cols'], 
                                    meta_mean = meta_mean_train, 
                                    meta_std = meta_std_train, 
                                    downsample_scale = hparams['downsample_scale'],
                                    cache_dir = hparams['cache_dir'],
                                    n_slices=hparams['n_slices'] )    
    if df_test is not None:
        test_data = DespecklingDataset(df_test, meta_cols = hparams['meta_cols'], 
                                    meta_mean = meta_mean_train, 
                                    meta_std = meta_std_train, 
                                    downsample_scale = hparams['downsample_scale'],
                                    cache_dir = hparams['cache_dir'])  
    else:
        test_data = None


    return train_data, val_data, test_data, meta_train_dict

def warmup_cache(hparams): 
    print("Warming up cache...")
    df         = pd.read_csv(hparams['df_path'])
    n_slices = hparams['n_slices']

    ref_dataset = DespecklingDataset(
        df               = df,
        meta_cols        = hparams['meta_cols'],
        downsample_scale = hparams['downsample_scale'],
        cache_dir        = hparams['cache_dir'],
        n_slices         = n_slices
    )

    paths = list(df['image_path']) + list(df['gt_path'])
    total = len(paths) * n_slices

    for i, path in enumerate(paths):
        for slice_idx in range(n_slices):
            ref_dataset._load_image(path, slice_idx)
            completed = i * n_slices + slice_idx + 1
            if completed % 100 == 0:
                print(f"  {completed}/{total}")
                
    print("Cache warmup complete.")
