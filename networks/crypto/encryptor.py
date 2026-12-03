import torch
import torch.nn as nn
import torch.nn.functional as F

class TextureEncryptor(nn.Module):
    def __init__(self, key_dim=512, feature_dim=16, hidden_dim=256,
                 use_spatial=True, grid_size=32, base_ch=8,
                 gamma_scale=0.2, beta_scale=0.2,
                 target_code_dim=0, target_cond_scale=0.35,
                 target_condition_mode="merge"):
        """
        Args:
            key_dim: Dimension of the input key.
            feature_dim: Dimension of the feature map channels (C).
            use_spatial: If True, produce spatially-varying affine params.
            grid_size: Spatial resolution to predict gamma/beta before upsampling.
            base_ch: Channel width for spatial key map.
        """
        super().__init__()
        self.key_dim = key_dim
        self.feature_dim = feature_dim
        self.use_spatial = use_spatial
        self.grid_size = grid_size
        self.base_ch = base_ch
        self.gamma_scale = gamma_scale
        self.beta_scale = beta_scale
        self.target_condition_mode = str(target_condition_mode or "merge").lower()
        self.target_code_dim = int(target_code_dim or 0)
        if self.target_condition_mode == "off":
            self.target_code_dim = 0
        self.target_cond_scale = float(target_cond_scale)
        self.target_proj = None
        if self.target_code_dim > 0:
            self.target_proj = nn.Linear(self.target_code_dim, key_dim)
            nn.init.xavier_uniform_(self.target_proj.weight, gain=0.05)
            nn.init.zeros_(self.target_proj.bias)


        self.style_mlp = nn.Sequential(
            nn.Linear(key_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim * 2)
        )
        nn.init.zeros_(self.style_mlp[-1].weight)
        nn.init.zeros_(self.style_mlp[-1].bias)


        if self.use_spatial:
            self.key_fc = nn.Sequential(
                nn.Linear(key_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, base_ch * grid_size * grid_size),
            )
            self.spatial_conv = nn.Conv2d(base_ch + 2, feature_dim * 2, kernel_size=1, stride=1, padding=0)
            nn.init.zeros_(self.spatial_conv.weight)
            nn.init.zeros_(self.spatial_conv.bias)

    def _fit_target_code(self, target_code, key):
        if self.target_proj is None or target_code is None or self.target_code_dim <= 0:
            return None
        if target_code.dim() == 1:
            target_code = target_code.unsqueeze(0)
        if target_code.shape[0] != key.shape[0]:
            if target_code.shape[0] == 1:
                target_code = target_code.expand(key.shape[0], -1)
            else:
                reps = (key.shape[0] // target_code.shape[0]) + 1
                target_code = target_code.repeat(reps, 1)[: key.shape[0]]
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
        return target_code.to(device=key.device)

    def condition_key(self, key, target_code=None):
        """Merge the cryptographic key with an optional target identity code.

        The transform remains exactly reversible because encrypt/decrypt receive
        the same merged condition.  When target_code is absent, this is the old
        key-only path.
        """
        target_code = self._fit_target_code(target_code, key)
        if target_code is None:
            return key
        proj_in = target_code.to(dtype=self.target_proj.weight.dtype)
        target_delta = self.target_proj(proj_in).to(dtype=key.dtype)
        return key + self.target_cond_scale * torch.tanh(target_delta)

    def compute_style(self, key, spatial_size=None, device=None, target_code=None):
        """
        Args:
            key: [B, key_dim]
            spatial_size: (H, W) if spatial gamma/beta are needed.
        Returns:
            gamma, beta: [B, C, H, W] or [B, C, 1, 1]
        """
        key = self.condition_key(key, target_code=target_code)
        if not self.use_spatial or spatial_size is None:
            style = self.style_mlp(key)
            gamma, beta = torch.chunk(style, 2, dim=1)
            gamma = 1.0 + self.gamma_scale * torch.tanh(gamma)
            beta = self.beta_scale * torch.tanh(beta)
            return gamma, beta

        H, W = spatial_size
        B = key.shape[0]
        device = device or key.device
        K = self.grid_size

        key_map = self.key_fc(key).view(B, self.base_ch, K, K)


        y = torch.linspace(-1.0, 1.0, K, device=device)
        x = torch.linspace(-1.0, 1.0, K, device=device)

        yy, xx = torch.meshgrid(y, x)
        coords = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(B, -1, -1, -1)

        feat = torch.cat([key_map, coords], dim=1)
        style = self.spatial_conv(feat)
        gamma, beta = torch.chunk(style, 2, dim=1)
        gamma = 1.0 + self.gamma_scale * torch.tanh(gamma)
        beta = self.beta_scale * torch.tanh(beta)


        gamma_dtype = gamma.dtype
        beta_dtype = beta.dtype
        gamma = F.interpolate(gamma.float(), size=(H, W), mode="bilinear", align_corners=False).to(gamma_dtype)
        beta = F.interpolate(beta.float(), size=(H, W), mode="bilinear", align_corners=False).to(beta_dtype)

        return gamma, beta

    def encrypt(self, features, key, target_code=None):
        """
        Args:
            features: [B, C, H, W]
            key: [B, key_dim]
        Returns:
            enc_features: [B, C, H, W]
        """
        spatial_size = None
        if features.dim() == 4:
            spatial_size = (features.shape[2], features.shape[3])
        gamma, beta = self.compute_style(
            key, spatial_size=spatial_size, device=features.device, target_code=target_code
        )


        if features.dim() == 4:
            if gamma.dim() == 2:
                gamma = gamma.view(-1, self.feature_dim, 1, 1)
                beta = beta.view(-1, self.feature_dim, 1, 1)
        elif features.dim() == 2:
            gamma = gamma.view(-1, self.feature_dim)
            beta = beta.view(-1, self.feature_dim)

        return features * gamma + beta

    def decrypt(self, features, key, target_code=None):
        spatial_size = None
        if features.dim() == 4:
            spatial_size = (features.shape[2], features.shape[3])
        gamma, beta = self.compute_style(
            key, spatial_size=spatial_size, device=features.device, target_code=target_code
        )

        if features.dim() == 4:
            if gamma.dim() == 2:
                gamma = gamma.view(-1, self.feature_dim, 1, 1)
                beta = beta.view(-1, self.feature_dim, 1, 1)
        elif features.dim() == 2:
            gamma = gamma.view(-1, self.feature_dim)
            beta = beta.view(-1, self.feature_dim)


        return (features - beta) / (gamma + 1e-8)


class _KeyConditionedCouplingBlock(nn.Module):
    def __init__(
        self,
        feature_dim,
        key_dim,
        hidden_ch=64,
        cond_ch=16,
        scale=0.10,
        shift=0.05,
        flip=False,
        work_size=128,
        target_code_dim=0,
        target_cond_scale=0.35,
        target_condition_mode="merge",
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.ca = self.feature_dim // 2
        self.cb = self.feature_dim - self.ca
        self.scale = float(scale)
        self.shift = float(shift)
        self.flip = bool(flip)
        self.work_size = int(work_size)
        self.target_condition_mode = str(target_condition_mode or "merge").lower()
        self.target_code_dim = int(target_code_dim or 0)
        if self.target_condition_mode == "off":
            self.target_code_dim = 0
        self.target_cond_scale = float(target_cond_scale)

        cond_in_dim = key_dim
        if self.target_condition_mode == "concat" and self.target_code_dim > 0:
            cond_in_dim = key_dim + self.target_code_dim
        self.key_proj = nn.Linear(cond_in_dim, cond_ch)
        self.target_proj = None
        if self.target_condition_mode != "concat" and self.target_code_dim > 0:
            self.target_proj = nn.Linear(self.target_code_dim, key_dim)
            nn.init.xavier_uniform_(self.target_proj.weight, gain=0.05)
            nn.init.zeros_(self.target_proj.bias)
        self.net = nn.Sequential(
            nn.Conv2d(self.ca + cond_ch + 2, hidden_ch, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_ch, self.cb * 2, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _fit_target_code(self, target_code, key):
        if target_code is None or self.target_code_dim <= 0:
            return None
        if target_code.dim() == 1:
            target_code = target_code.unsqueeze(0)
        if target_code.shape[0] != key.shape[0]:
            if target_code.shape[0] == 1:
                target_code = target_code.expand(key.shape[0], -1)
            else:
                reps = (key.shape[0] // target_code.shape[0]) + 1
                target_code = target_code.repeat(reps, 1)[: key.shape[0]]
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
        return target_code.to(device=key.device)

    def _condition_vector(self, key, target_code=None):
        target_code = self._fit_target_code(target_code, key)
        if self.target_condition_mode == "concat":
            if self.target_code_dim <= 0:
                return key
            if target_code is None:
                target_code = torch.zeros(
                    key.shape[0],
                    self.target_code_dim,
                    device=key.device,
                    dtype=key.dtype,
                )
            target_cond = self.target_cond_scale * target_code.to(dtype=key.dtype)
            return torch.cat([key, target_cond], dim=-1)
        if target_code is None or self.target_code_dim <= 0:
            return key
        proj_in = target_code.to(dtype=self.target_proj.weight.dtype)
        target_delta = self.target_proj(proj_in).to(dtype=key.dtype)
        return key + self.target_cond_scale * torch.tanh(target_delta)

    def _conditioning(self, x_a, key, target_code=None):
        B, _, H, W = x_a.shape
        cond = self._condition_vector(key, target_code=target_code)
        key_cond = self.key_proj(cond).to(dtype=x_a.dtype)
        key_cond = key_cond.view(B, -1, 1, 1).expand(-1, -1, H, W)

        y = torch.linspace(-1.0, 1.0, H, device=x_a.device, dtype=x_a.dtype)
        x = torch.linspace(-1.0, 1.0, W, device=x_a.device, dtype=x_a.dtype)
        yy, xx = torch.meshgrid(y, x)
        coords = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(B, -1, -1, -1)
        return torch.cat([x_a, key_cond, coords], dim=1)

    def _style(self, x_a, key, target_code=None):
        H, W = x_a.shape[-2:]
        x_work = x_a


        if self.work_size > 0 and max(H, W) > self.work_size:
            scale = float(self.work_size) / float(max(H, W))
            h_work = max(1, int(round(H * scale)))
            w_work = max(1, int(round(W * scale)))
            x_work = F.interpolate(
                x_a.float(), size=(h_work, w_work), mode="bilinear", align_corners=False
            ).to(dtype=x_a.dtype)

        style = self.net(self._conditioning(x_work, key, target_code=target_code))
        if style.shape[-2:] != (H, W):
            style_dtype = style.dtype
            style = F.interpolate(style.float(), size=(H, W), mode="bilinear", align_corners=False).to(style_dtype)
        log_s, t = torch.chunk(style, 2, dim=1)


        log_s = self.scale * torch.tanh(log_s)
        t = self.shift * torch.tanh(t)
        return log_s, t

    def _split(self, x):
        if self.flip:
            x = torch.flip(x, dims=[1])
        x_a, x_b = x[:, : self.ca], x[:, self.ca :]
        return x_a, x_b

    def _merge(self, x_a, x_b):
        y = torch.cat([x_a, x_b], dim=1)
        if self.flip:
            y = torch.flip(y, dims=[1])
        return y

    def forward(self, x, key, target_code=None):
        x_a, x_b = self._split(x)
        log_s, t = self._style(x_a, key, target_code=target_code)
        y_b = x_b * torch.exp(log_s) + t
        return self._merge(x_a, y_b)

    def inverse(self, y, key, target_code=None):
        y_a, y_b = self._split(y)
        log_s, t = self._style(y_a, key, target_code=target_code)
        x_b = (y_b - t) * torch.exp(-log_s)
        return self._merge(y_a, x_b)


class TextureCouplingEncryptor(nn.Module):
    """Affine texture crypto plus shallow reversible coupling blocks.

    The public API matches TextureEncryptor. The affine path preserves the old
    behavior; coupling blocks are zero-initialized and reversible, so enabling
    this module should start close to the previous model and then learn stronger
    key-conditioned identity shifts without adding a post-processing branch.
    """

    def __init__(
        self,
        key_dim=512,
        feature_dim=16,
        hidden_dim=256,
        use_spatial=True,
        grid_size=32,
        base_ch=8,
        gamma_scale=0.2,
        beta_scale=0.2,
        num_blocks=2,
        coupling_hidden_ch=64,
        coupling_cond_ch=16,
        coupling_scale=0.10,
        coupling_shift=0.05,
        coupling_work_size=128,
        target_code_dim=0,
        target_cond_scale=0.35,
        target_condition_mode="merge",
        affine_target_aware=True,
    ):
        super().__init__()
        affine_target_code_dim = target_code_dim if bool(affine_target_aware) else 0
        self.affine = TextureEncryptor(
            key_dim=key_dim,
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            use_spatial=use_spatial,
            grid_size=grid_size,
            base_ch=base_ch,
            gamma_scale=gamma_scale,
            beta_scale=beta_scale,
            target_code_dim=affine_target_code_dim,
            target_cond_scale=target_cond_scale,
            target_condition_mode="merge",
        )
        self.blocks = nn.ModuleList()
        if feature_dim >= 2:
            for i in range(int(num_blocks)):
                self.blocks.append(
                    _KeyConditionedCouplingBlock(
                        feature_dim=feature_dim,
                        key_dim=key_dim,
                        hidden_ch=coupling_hidden_ch,
                        cond_ch=coupling_cond_ch,
                        scale=coupling_scale,
                        shift=coupling_shift,
                        flip=bool(i % 2),
                        work_size=coupling_work_size,
                        target_code_dim=target_code_dim,
                        target_cond_scale=target_cond_scale,
                        target_condition_mode=target_condition_mode,
                    )
                )

    def encrypt(self, features, key, target_code=None):
        x = self.affine.encrypt(features, key, target_code=target_code)
        if x.dim() != 4:
            return x
        for block in self.blocks:
            x = block(x, key, target_code=target_code)
        return x

    def decrypt(self, features, key, target_code=None):
        x = features
        if x.dim() == 4:
            for block in reversed(self.blocks):
                x = block.inverse(x, key, target_code=target_code)
        return self.affine.decrypt(x, key, target_code=target_code)
