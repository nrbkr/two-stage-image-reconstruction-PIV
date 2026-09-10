import torch
import torch.nn as nn
from torch.nn import MSELoss, L1Loss, SmoothL1Loss
from .util import ssim_torch


class SimilarityLossDiff_L2(nn.Module):
    """
    Torch implementation of similarity loss based on L2 loss
    """
    def __init__(self):
        super(SimilarityLossDiff_L2, self).__init__()

    def forward(self, img1, img2):

        diff_norm_min = min(img1.min(),img2.min())
        diff_norm_max = max(img1.max(),img2.max())
        
        sim_map = ((1 - torch.abs(img2 - img1)) - diff_norm_min)/(diff_norm_max - diff_norm_min)  
        loss = (abs(1 - sim_map)**2).mean()

        return loss

class SimilarityLossDiff_L1(nn.Module):
    """
    Torch implementation of similarity loss based on L1 loss
    """
    def __init__(self):
        super(SimilarityLossDiff_L1, self).__init__()

    def forward(self, img1, img2):

        diff_norm_min = min(img1.min(),img2.min())
        diff_norm_max = max(img1.max(),img2.max())
        
        sim_map = ((1 - torch.abs(img2 - img1)) - diff_norm_min)/(diff_norm_max - diff_norm_min)  
        loss = (1 - sim_map).mean()

        return loss

class SimilarityLossDiff(nn.Module):
    """
    Torch implementation of similarity loss based on custom penalty function
    """
    def __init__(self):
        super(SimilarityLossDiff, self).__init__()

    def forward(self, img1, img2):

        diff_norm_min = min(img1.min(),img2.min())
        diff_norm_max = max(img1.max(),img2.max())
        
        sim_map = ((1 - torch.abs(img2 - img1)) - diff_norm_min)/(diff_norm_max - diff_norm_min)  
        loss = (1 - sim_map**2).mean()

        return loss

class SSIMLoss(nn.Module):
    """
    SSIM-based loss:  L = 1 - SSIM(pred, target)

    Minimising this loss maximises structural similarity.

    Parameters
    ----------
    data_range  : float  max pixel value (default 1.0)
    window_size : int    Gaussian window side length (default 7, skimage default)
    sigma       : float  Gaussian sigma (default 1.5, skimage default)
    K1, K2      : float  stability constants (skimage defaults)

    """

    def __init__(
        self,
        LossOption: str = "L1",
        data_range: float = 1.0,
        window_size: int = 7,
        sigma: float = 1.5,
        K1: float = 0.01,
        K2: float = 0.03,
    ) -> None:
        super().__init__()
        self.data_range  = data_range
        self.window_size = window_size
        self.sigma       = sigma
        self.K1          = K1
        self.K2          = K2
        self.LossOption  = LossOption

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        score = ssim_torch(
            pred, target,
            data_range=self.data_range,
            window_size=self.window_size,
            sigma=self.sigma,
            K1=self.K1,
            K2=self.K2,
        )
        if self.LossOption == "L2":
            return (1.0 - score)**2
        else:
            return 1.0 - score

    def extra_repr(self) -> str:
        return (
            f"data_range={self.data_range}, window_size={self.window_size}, "
            f"sigma={self.sigma}, K1={self.K1}, K2={self.K2}"
        )


"""
From here only selecting loss
"""

def select_loss_function(loss_function_str = 'L2'):
    
    if loss_function_str == 'L1':
        loss_function = L1Loss()
    elif loss_function_str == 'L2':
        loss_function = MSELoss()
    elif loss_function_str == 'SmoothL1':
        loss_function = SmoothL1Loss()
    elif loss_function_str == 'SimilarityLossDiff':
        loss_function = SimilarityLossDiff()
    elif loss_function_str == 'SimilarityLossDiff_L1':
        loss_function = SimilarityLossDiff_L1()
    elif loss_function_str == 'SimilarityLossDiff_L2':
        loss_function = SimilarityLossDiff_L2()
    elif loss_function_str == 'SSIMLoss_L1':
        loss_function = SSIMLoss()
    elif loss_function_str == 'SSIMLoss_L2':
        loss_function = SSIMLoss(LossOption="L2")
    else:
        print(f"Selected function {loss_function_str} not recognized!")
        return 0
    
    print(f"Loss function selected: {loss_function_str}")
    return loss_function