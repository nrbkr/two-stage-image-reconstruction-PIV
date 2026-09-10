import torch
import torch.nn as nn
from torch.nn import MSELoss, L1Loss, SmoothL1Loss


class CharbonnierLoss(nn.Module):
    def __init__(self, epsilon=1e-6):
        super(CharbonnierLoss, self).__init__()
        self.epsilon = epsilon

    def forward(self, prediction, target):
        diff = prediction - target
        loss = torch.sqrt(diff * diff + self.epsilon)
        return torch.mean(loss)


class Noise2NoiseMSELoss(nn.Module):
    """
    Canonical Noise2Noise loss assuming additive zero-mean Gaussian noise.
    """
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        loss = (pred - target) ** 2
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss

class Noise2NoisePoissonLoss(nn.Module):
    """
    Noise2Noise loss for Poisson-distributed observations.
    Assumes pred >= 0 (use Softplus or equivalent).
    """
    def __init__(self, eps=1e-8, reduction="mean"):
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred, target):
        # Ensure numerical stability
        pred = torch.clamp(pred, min=self.eps)

        loss = pred - target * torch.log(pred)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss

class Noise2NoiseAnscombeLoss(nn.Module):
    """
    Noise2Noise loss using the Anscombe variance-stabilizing transform.
    Suitable for Poisson or Poisson-Gaussian noise.
    """
    def __init__(self, eps=1e-8, reduction="mean"):
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    @staticmethod
    def anscombe(x):
        return 2.0 * torch.sqrt(x + 3.0 / 8.0)

    def forward(self, pred, target):
        # Clamp to avoid sqrt of negatives
        pred = torch.clamp(pred, min=0.0)
        target = torch.clamp(target, min=0.0)

        loss = (self.anscombe(pred) - self.anscombe(target)) ** 2

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


def select_loss_function(loss_function_str = 'L2'):
    
    if loss_function_str == 'L1':
        loss_function = L1Loss()
    elif loss_function_str == 'L2':
        loss_function = MSELoss()
    elif loss_function_str == 'SmoothL1':
        loss_function = SmoothL1Loss()
    elif loss_function_str == 'Charbonnier':
        loss_function = CharbonnierLoss()
    elif loss_function_str == 'N2N_L2':
        loss_function = Noise2NoiseMSELoss()
    elif loss_function_str == 'N2N_possion':
        loss_function = Noise2NoisePoissonLoss()
    elif loss_function_str == 'N2N_anscombe':
        loss_function = Noise2NoiseAnscombeLoss()
    else:
        print(f"Selected function {loss_function_str} not recognized!")
        return 0
    
    print(f"Loss function selected: {loss_function_str}")
    return loss_function