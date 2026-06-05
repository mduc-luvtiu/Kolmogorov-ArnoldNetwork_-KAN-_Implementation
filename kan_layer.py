import torch
import torch.nn as nn
import torch.nn.functional as F

class KANLayer(nn.Module):
    """
    A single Kolmogorov-Arnold Network (KAN) Layer.
    Maps an input of `in_features` to an output of `out_features`.
    Each edge contains a learnable 1D B-spline activation function along with a SiLU residual base.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        base_activation=nn.SiLU,
        grid_eps: float = 0.02,
        grid_range: tuple = (-1, 1),
    ):
        super(KANLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.grid_eps = grid_eps

        # Initialize the base grid
        h = (grid_range[1] - grid_range[0]) / grid_size
        
        # Grid points extending beyond the bounds for B-splines
        grid = (
            (
                torch.arange(-spline_order, grid_size + spline_order + 1) * h
                + grid_range[0]
            )
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)

        # Base weight (for the residual SiLU)
        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        
        # Spline weight (coefficients for B-splines)
        # We have (grid_size + spline_order) control points per feature
        self.spline_weight = nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
        )
        
        self.base_activation = base_activation()

        self.reset_parameters()

    def reset_parameters(self):
        # Base weight initialization
        nn.init.kaiming_uniform_(self.base_weight, a=5 ** 0.5)
        self.base_weight.data *= self.scale_base
        
        # Spline weight initialization (small noise)
        with torch.no_grad():
            self.spline_weight.data.copy_(
                (self.scale_spline if self.scale_spline > 0 else 1.0)
                * (
                    torch.rand(self.out_features, self.in_features, self.grid_size + self.spline_order)
                    - 0.5
                ) * 2.0 * self.scale_noise / self.grid_size
            )

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate B-spline basis functions for given x.
        x: (batch_size, in_features)
        Returns: (batch_size, in_features, grid_size + spline_order)
        """
        # x is expanded to compare with the grid
        x = x.unsqueeze(-1)

        # Initialize degree 0 B-splines
        bases = ((x >= self.grid[:, :-1]) & (x < self.grid[:, 1:])).to(x.dtype)
        
        # Iteratively compute higher degree B-splines using Cox-de Boor formula
        for k in range(1, self.spline_order + 1):
            denom1 = self.grid[:, k:-1] - self.grid[:, : -(k + 1)]
            denom2 = self.grid[:, k + 1 :] - self.grid[:, 1:-k]
            
            # Prevent division by zero
            denom1 = torch.where(denom1 == 0, 1e-8, denom1)
            denom2 = torch.where(denom2 == 0, 1e-8, denom2)
            
            bases = (
                (x - self.grid[:, : -(k + 1)])
                / denom1
                * bases[:, :, :-1]
            ) + (
                (self.grid[:, k + 1 :] - x)
                / denom2
                * bases[:, :, 1:]
            )

        return bases

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch_size, in_features)
        Returns: (batch_size, out_features)
        """
        # Base activation output (residual)
        base_output = F.linear(self.base_activation(x), self.base_weight)

        # Evaluate B-spline bases
        # b_splines output: (batch_size, in_features, grid_size + spline_order)
        spline_bases = self.b_splines(x)

        # Multiply by spline weights and sum
        # Reshape for efficient matrix multiplication
        spline_bases = spline_bases.view(x.size(0), -1)
        spline_weight = self.spline_weight.view(self.out_features, -1)
        
        spline_output = F.linear(spline_bases, spline_weight)
        
        return base_output + spline_output

    def update_grid(self, x: torch.Tensor, margin: float = 0.01):
        """
        Updates the grid points according to the distribution of input activations.
        This adapts the spline ranges to the data on the fly.
        """
        with torch.no_grad():
            batch_size = x.size(0)
            
            # Find the empirical min and max for each feature
            x_min, _ = torch.min(x, dim=0)
            x_max, _ = torch.max(x, dim=0)
            
            # Calculate range and margin
            range_x = x_max - x_min
            # Prevent zero range for constant features
            range_x = torch.clamp(range_x, min=1e-5)
            x_min = x_min - margin * range_x
            x_max = x_max + margin * range_x
            
            # Create new uniform grids
            h = (x_max - x_min) / self.grid_size
            
            # Expanding to correct dimensions
            steps = torch.arange(-self.spline_order, self.grid_size + self.spline_order + 1, device=x.device)
            new_grid = x_min.unsqueeze(1) + steps.unsqueeze(0) * h.unsqueeze(1)
            
            self.grid.copy_(new_grid)
