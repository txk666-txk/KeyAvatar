import math

import torch
import torch.nn as nn


class ExplicitIdentityCarrier(nn.Module):
    """Low-frequency target-conditioned residual in texture-latent space.

    The residual is added after encryption and subtracted before decryption.
    This gives encrypted C a coherent target identity carrier while preserving
    the correct-key inverse path.
    """

    def __init__(
        self,
        feature_dim,
        target_code_dim=512,
        hidden_dim=192,
        num_basis=10,
        scale=0.035,
        basis_version="legacy",
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.target_code_dim = int(target_code_dim)
        self.num_basis = max(int(num_basis), 1)
        self.scale = float(scale)
        self.basis_version = str(basis_version or "legacy").lower()

        self.mlp = nn.Sequential(
            nn.Linear(self.target_code_dim, int(hidden_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(hidden_dim), self.feature_dim * self.num_basis),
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

    def _basis(self, height, width, device, dtype):
        y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype).view(height, 1)
        x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype).view(1, width)
        xx = x.expand(height, width)
        yy = y.expand(height, width)

        pi = math.pi
        maps = [
            torch.ones_like(xx),
            xx,
            yy,
            xx * yy,
            xx.pow(2),
            yy.pow(2),
            torch.sin(pi * xx),
            torch.cos(pi * xx),
            torch.sin(pi * yy),
            torch.cos(pi * yy),
            torch.sin(2.0 * pi * xx),
            torch.sin(2.0 * pi * yy),
        ]
        if self.num_basis > len(maps):
            maps.extend([torch.cos(2.0 * pi * xx), torch.cos(2.0 * pi * yy)])
        if self.basis_version not in {"legacy", "v1"}:
            diag_p = (xx + yy) / math.sqrt(2.0)
            diag_m = (xx - yy) / math.sqrt(2.0)

            def broad_gauss(cx, cy, sx=0.75, sy=0.75):
                return torch.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))

            maps.extend([
                torch.sin(pi * diag_p),
                torch.sin(pi * diag_m),
                torch.cos(pi * diag_p),
                torch.cos(pi * diag_m),
                broad_gauss(0.0, 0.0, 0.95, 0.95),
                broad_gauss(0.0, 0.45, 0.80, 0.70),
                broad_gauss(-0.45, 0.10, 0.70, 0.75),
                broad_gauss(0.45, 0.10, 0.70, 0.75),
            ])
        basis = torch.stack(maps[: self.num_basis], dim=0)

        mean = basis.mean(dim=(1, 2), keepdim=True)
        std = basis.std(dim=(1, 2), keepdim=True).clamp_min(1e-4)
        basis = (basis - mean) / std
        basis[0] = 1.0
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
        coeff = coeff.view(batch_size, self.num_basis, self.feature_dim)
        coeff = torch.tanh(coeff).to(dtype=features.dtype)

        basis = self._basis(height, width, features.device, features.dtype)
        basis = basis.view(1, self.num_basis, 1, height, width)
        delta = (coeff.view(batch_size, self.num_basis, channels, 1, 1) * basis).sum(dim=1)
        delta = delta * (self.scale / max(math.sqrt(float(self.num_basis)), 1.0))
        return delta.to(dtype=features.dtype)
