import torch
import torch.nn as nn


class FiLMGenerator(nn.Module):
    """
    Generates FiLM parameters (gamma, beta) from a metadata vector z.

    Args:
        z_dim:      length of the input metadata vector
        n_channels: number of feature channels to condition
        hidden_dim: width of the hidden layer

    Returns:
        Two tensor of shape [B, n_channels] where the first tensor is
         gamma (scale) and the second is beta (shift)
    """
    def __init__(self, z_dim: int, n_channels: int, hidden_dim: int = 64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * n_channels)
        )

        # Initialised near zero
        # gamma = 1 + delta_gamma, so this starts as near-identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.net(z)                           # [B, 2 * n_channels]
        delta_gamma, beta = out.chunk(2, dim=1)     # [B, n_channels] each
        gamma = 1.0 + delta_gamma                   # identity residual
        return gamma, beta