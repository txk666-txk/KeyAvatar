import torch
import torch.nn as nn
import torch.nn.functional as F


class GeoEncryptor(nn.Module):
    """Key-conditioned lightweight geometry offset predictor on FLAME UV domain."""

    def __init__(self, key_dim=512, hidden_dim=256, grid_size=32, base_ch=8, delta_scale=0.0015):
        super().__init__()
        self.key_dim = key_dim
        self.grid_size = grid_size
        self.base_ch = base_ch
        self.delta_scale = float(delta_scale)

        self.key_fc = nn.Sequential(
            nn.Linear(key_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, base_ch * grid_size * grid_size),
        )


        self.decoder = nn.Sequential(
            nn.Conv2d(base_ch + 2, hidden_dim // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, 3, kernel_size=1),
        )


        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def compute_offsets(self, key, flame_uvcoords):
        """
        Args:
            key: [B, key_dim]
            flame_uvcoords: [B, 1, V, 2], values in [-1, 1]
        Returns:
            offsets: [B, V, 3]
        """
        B = key.shape[0]
        K = self.grid_size
        device = key.device

        key_map = self.key_fc(key).view(B, self.base_ch, K, K)

        y = torch.linspace(-1.0, 1.0, K, device=device)
        x = torch.linspace(-1.0, 1.0, K, device=device)
        try:
            yy, xx = torch.meshgrid(y, x, indexing="ij")
        except TypeError:
            yy, xx = torch.meshgrid(y, x)
        coords = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(B, -1, -1, -1)

        feat = torch.cat([key_map, coords], dim=1)
        disp_grid = self.decoder(feat)
        disp_grid = self.delta_scale * torch.tanh(disp_grid)

        offsets = F.grid_sample(disp_grid, flame_uvcoords, align_corners=True)[:, :, 0].permute(0, 2, 1)
        return offsets
