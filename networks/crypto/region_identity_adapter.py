import math

import torch
import torch.nn as nn


class RegionIdentityAdapter(nn.Module):
    """Target-conditioned low-frequency regional residual in latent texture space.

    This is deliberately broader than a patch residual.  It gives the encryptor
    a reversible carrier focused on inner-face, nose, mouth, and cheek regions,
    so identity motion does not need to collapse into eye-only or spot-like cues.
    """

    def __init__(
        self,
        feature_dim,
        target_code_dim=512,
        hidden_dim=256,
        scale=0.028,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.target_code_dim = int(target_code_dim)
        self.scale = float(scale)
        self.region_count = 6

        self.mlp = nn.Sequential(
            nn.Linear(self.target_code_dim, int(hidden_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(hidden_dim), self.feature_dim * self.region_count),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def _fit_code(self, target_code, batch_size, device):
        if target_code is None or self.target_code_dim <= 0:
            return None
        if target_code.dim() == 1:
            target_code = target_code.unsqueeze(0)
        if target_code.shape[0] != batch_size:
            if target_code.shape[0] == 1:
                target_code = target_code.expand(batch_size, -1)
            else:
                reps = (batch_size // target_code.shape[0]) + 1
                target_code = target_code.repeat(reps, 1)[:batch_size]
        if target_code.shape[-1] < self.target_code_dim:
            pad = torch.zeros(
                target_code.shape[0],
                self.target_code_dim - target_code.shape[-1],
                device=target_code.device,
                dtype=target_code.dtype,
            )
            target_code = torch.cat([target_code, pad], dim=-1)
        elif target_code.shape[-1] > self.target_code_dim:
            target_code = target_code[:, : self.target_code_dim]
        return target_code.to(device=device)

    def _region_basis(self, height, width, device, dtype):
        y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype).view(height, 1)
        x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype).view(1, width)
        xx = x.expand(height, width)
        yy = y.expand(height, width)

        def gaussian(cx, cy, sx, sy):
            return torch.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))


        maps = [
            gaussian(0.00, 0.00, 0.86, 0.84),
            gaussian(0.00, -0.12, 0.34, 0.44),
            gaussian(0.00, 0.34, 0.42, 0.22),
            gaussian(-0.46, 0.08, 0.48, 0.46),
            gaussian(0.46, 0.08, 0.48, 0.46),
            gaussian(0.00, 0.16, 0.68, 0.46),
        ]
        basis = torch.stack(maps, dim=0)
        peak = basis.amax(dim=(1, 2), keepdim=True).clamp_min(1e-4)
        basis = basis / peak
        return basis

    def forward(self, features, target_code):
        if features is None or features.dim() != 4:
            return None
        batch_size, channels, height, width = features.shape
        if channels != self.feature_dim:
            return None

        code = self._fit_code(target_code, batch_size, features.device)
        if code is None:
            return None

        mlp_dtype = self.mlp[0].weight.dtype
        coeff = self.mlp(code.to(dtype=mlp_dtype))
        coeff = coeff.view(batch_size, self.region_count, self.feature_dim)
        coeff = torch.tanh(coeff).to(dtype=features.dtype)

        basis = self._region_basis(height, width, features.device, features.dtype)
        basis = basis.view(1, self.region_count, 1, height, width)
        delta = (coeff.view(batch_size, self.region_count, channels, 1, 1) * basis).sum(dim=1)
        delta = delta * (self.scale / max(math.sqrt(float(self.region_count)), 1.0))
        return delta.to(dtype=features.dtype)
