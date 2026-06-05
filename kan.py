import torch
import torch.nn as nn
from kan_layer import KANLayer

class KAN(nn.Module):
    """
    Kolmogorov-Arnold Network (KAN) composed of multiple KANLayer modules.
    """
    def __init__(
        self,
        layers_hidden: list[int],
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        base_activation=nn.SiLU,
        grid_eps: float = 0.02,
        grid_range: tuple = (-1, 1),
    ):
        """
        layers_hidden: List specifying the number of nodes in each layer. 
                       E.g., [2, 5, 1] means input dim 2, hidden layer 5, output dim 1.
        """
        super(KAN, self).__init__()
        self.grid_size = grid_size
        self.spline_order = spline_order
        
        self.layers = nn.ModuleList()
        for in_features, out_features in zip(layers_hidden[:-1], layers_hidden[1:]):
            self.layers.append(
                KANLayer(
                    in_features,
                    out_features,
                    grid_size=grid_size,
                    spline_order=spline_order,
                    scale_noise=scale_noise,
                    scale_base=scale_base,
                    scale_spline=scale_spline,
                    base_activation=base_activation,
                    grid_eps=grid_eps,
                    grid_range=grid_range,
                )
            )

    def forward(self, x: torch.Tensor, update_grid=False) -> torch.Tensor:
        """
        Forward pass.
        If update_grid=True, updates the B-spline grid based on the current activation values.
        """
        for layer in self.layers:
            if update_grid:
                layer.update_grid(x)
            x = layer(x)
        return x
