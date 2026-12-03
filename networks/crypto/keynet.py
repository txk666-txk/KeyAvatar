import torch
import torch.nn as nn
import torch.nn.functional as F

class KeyNet(nn.Module):
    def __init__(
        self,
        key_dim=512,
        hidden_dim=512,
        num_layers=3,
        activation="silu",
        out_norm=True,
        learnable_out_scale=False,
        out_scale_init=1.0,
        use_target_embedding=False,
        num_target_embeddings=64,
    ):
        super().__init__()
        self.key_dim = key_dim
        self.out_norm = bool(out_norm)
        self.activation = str(activation).lower()
        self.learnable_out_scale = bool(learnable_out_scale)


        self.use_target_embedding = bool(use_target_embedding)
        self.num_target_embeddings = int(num_target_embeddings)
        if self.use_target_embedding and self.num_target_embeddings > 0:
            self.target_embedding = nn.Embedding(self.num_target_embeddings, key_dim)
            nn.init.normal_(self.target_embedding.weight, mean=0.0, std=0.02)
        else:
            self.target_embedding = None

        self.mapping = self._make_mlp(key_dim, hidden_dim, key_dim, num_layers)
        if self.learnable_out_scale:
            init = max(float(out_scale_init), 1e-3)

            self.out_scale_raw = nn.Parameter(torch.log(torch.expm1(torch.tensor(init))))
        else:
            self.register_buffer("out_scale_raw", torch.tensor(0.0))

    def _act(self):
        if self.activation == "relu":
            return nn.ReLU(inplace=True)
        if self.activation == "leaky_relu":
            return nn.LeakyReLU(0.1, inplace=True)
        if self.activation == "gelu":
            return nn.GELU()

        return nn.SiLU(inplace=True)

    def _make_mlp(self, in_dim, h_dim, out_dim, num_layers):
        layers = [nn.Linear(in_dim, h_dim), self._act()]
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(h_dim, h_dim))
            layers.append(self._act())
        layers.append(nn.Linear(h_dim, out_dim))
        return nn.Sequential(*layers)

    def forward(self, z, return_aux=False):
        """
        Args:
            z: [B, key_dim] - The raw key (seed).
            return_aux: if True, also return normalized seed for analysis.
        Returns:
            w: [B, key_dim] - The mapping key (style code).
        """
        z_norm = F.normalize(z, dim=1)
        w = self.mapping(z_norm)
        if self.out_norm:
            w = F.normalize(w, dim=1)
        if self.learnable_out_scale:
            scale = F.softplus(self.out_scale_raw) + 1e-6
            w = w * scale
        if return_aux:
            return {"z_norm": z_norm, "w": w}
        return w

    def generate_random_seed(self, batch_size, device="cuda"):

        z = torch.randn(batch_size, self.key_dim, device=device)
        return z

    def generate_random_key(self, batch_size, device="cuda"):

        z = self.generate_random_seed(batch_size, device=device)
        return self.forward(z)

    def key_from_target_id(self, target_ids, return_aux=False):
        """
        Args:
            target_ids: [B] int64 tensor
        """
        if self.target_embedding is None:
            raise RuntimeError("target_embedding is disabled; set use_target_embedding=True.")
        z = self.target_embedding(target_ids.long())
        return self.forward(z, return_aux=return_aux)
