import math

import torch
import torch.nn as nn


class GeometryIdentityCarrier(nn.Module):
    """Tiny target-conditioned geometry residual for visible encrypted faces.

    The residual is intentionally low-capacity and broad.  It gives C a small
    nose/mouth/cheek/inner-face shape carrier so identity does not have to be
    expressed only through eye texture or local dark patches.
    """

    def __init__(
        self,
        target_code_dim=512,
        hidden_dim=192,
        scale=0.0012,
        max_norm=0.0025,
        structure_scale=0.0,
        structure_max_norm=0.0,
        structure_axis_scale=(1.0, 0.72, 0.55),
    ):
        super().__init__()
        self.target_code_dim = int(target_code_dim)
        self.scale = float(scale)
        self.max_norm = float(max_norm)
        self.structure_scale = float(structure_scale)
        self.structure_max_norm = float(structure_max_norm)
        self.region_count = 6
        axis = torch.as_tensor(structure_axis_scale, dtype=torch.float32).view(1, 1, 1, 3)
        self.register_buffer("structure_axis_scale", axis, persistent=False)

        self.mlp = nn.Sequential(
            nn.Linear(self.target_code_dim, int(hidden_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(hidden_dim), self.region_count * 3),
        )


        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=1.0e-4)
        nn.init.zeros_(self.mlp[-1].bias)

        self.structure_mlp = nn.Sequential(
            nn.Linear(self.target_code_dim, int(hidden_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(hidden_dim), self.region_count * 3),
        )
        nn.init.normal_(self.structure_mlp[-1].weight, mean=0.0, std=1.0e-4)
        nn.init.zeros_(self.structure_mlp[-1].bias)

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

    def _region_basis(self, verts_uvs, allow_mask=None):


        u = verts_uvs[:, 0].float() * 2.0 - 1.0
        v = verts_uvs[:, 1].float() * 2.0 - 1.0

        def gaussian(cx, cy, sx, sy):
            return torch.exp(-0.5 * (((u - cx) / sx) ** 2 + ((v - cy) / sy) ** 2))

        maps = [
            gaussian(0.00, 0.00, 0.72, 0.76),
            gaussian(0.00, -0.12, 0.24, 0.38),
            gaussian(0.00, 0.32, 0.34, 0.20),
            gaussian(-0.38, 0.06, 0.34, 0.38),
            gaussian(0.38, 0.06, 0.34, 0.38),
            gaussian(0.00, 0.12, 0.56, 0.38),
        ]
        basis = torch.stack(maps, dim=0)
        if allow_mask is not None:
            basis = basis * allow_mask.float().view(1, -1)
        peak = basis.amax(dim=1, keepdim=True).clamp_min(1.0e-4)
        return basis / peak

    def forward(self, verts, target_code, verts_uvs, allow_mask=None, strength=1.0):
        if verts is None or verts.dim() != 3 or target_code is None:
            return None

        batch_size, num_verts, _ = verts.shape
        code = self._fit_code(target_code, batch_size, verts.device)
        if code is None:
            return None

        mlp_dtype = self.mlp[0].weight.dtype
        coeff = self.mlp(code.to(dtype=mlp_dtype)).view(batch_size, self.region_count, 3)
        coeff = torch.tanh(coeff).to(dtype=verts.dtype)

        basis = self._region_basis(verts_uvs.to(device=verts.device), allow_mask=allow_mask)
        basis = basis.to(device=verts.device, dtype=verts.dtype).view(1, self.region_count, num_verts, 1)


        axis_scale = torch.tensor([0.45, 0.35, 1.15], device=verts.device, dtype=verts.dtype).view(1, 1, 3)
        delta = (coeff[:, :, None, :] * basis).sum(dim=1)
        delta = delta * axis_scale * (self.scale / max(math.sqrt(float(self.region_count)), 1.0))
        delta = delta * float(max(strength, 0.0))

        if allow_mask is not None:
            delta = delta * allow_mask.to(device=verts.device, dtype=verts.dtype).view(1, num_verts, 1)

        max_norm = self.max_norm * float(max(strength, 0.0))
        if max_norm > 0.0:
            norm = delta.float().norm(dim=-1, keepdim=True)
            delta = delta * torch.clamp(max_norm / (norm + 1.0e-8), max=1.0).to(dtype=delta.dtype)

        if self.structure_scale > 0.0:
            struct_coeff = self.structure_mlp(code.to(dtype=mlp_dtype)).view(batch_size, self.region_count, 3)
            struct_coeff = torch.tanh(struct_coeff).to(dtype=verts.dtype)

            if allow_mask is not None:
                center_w = allow_mask.to(device=verts.device, dtype=verts.dtype).view(1, num_verts, 1)
                center = (verts * center_w).sum(dim=1, keepdim=True) / center_w.sum(dim=1, keepdim=True).clamp_min(1.0e-6)
            else:
                center = verts.mean(dim=1, keepdim=True)
            local = verts - center


            struct_basis = basis.view(1, self.region_count, num_verts, 1)
            axis_scale = self.structure_axis_scale.to(device=verts.device, dtype=verts.dtype)
            struct_delta = struct_coeff[:, :, None, :] * local[:, None, :, :] * struct_basis * axis_scale
            struct_delta = struct_delta.sum(dim=1)
            struct_delta = struct_delta * (self.structure_scale / max(math.sqrt(float(self.region_count)), 1.0))
            struct_delta = struct_delta * float(max(strength, 0.0))

            if allow_mask is not None:
                struct_delta = struct_delta * allow_mask.to(device=verts.device, dtype=verts.dtype).view(1, num_verts, 1)

            struct_max_norm = self.structure_max_norm * float(max(strength, 0.0))
            if struct_max_norm > 0.0:
                struct_norm = struct_delta.float().norm(dim=-1, keepdim=True)
                struct_delta = struct_delta * torch.clamp(
                    struct_max_norm / (struct_norm + 1.0e-8),
                    max=1.0,
                ).to(dtype=struct_delta.dtype)
            delta = delta + struct_delta
        return delta.to(dtype=verts.dtype)
