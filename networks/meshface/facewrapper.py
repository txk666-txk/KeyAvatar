import os
import cv2

import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

from pytorch3d.structures import Meshes
from pytorch3d.loss import mesh_laplacian_smoothing, mesh_normal_consistency

from networks.meshface.neural2rgb.pixel_decoder import PixelDecoder
from networks.meshface.rotation_utils import build_rotation
from networks.meshface.textures.neural_texture import NeuralTexture
from networks.meshface.textures.detail_decoder import DynamicDecoder
from networks.meshface.textures.detail_decoder import ViewDecoder
from networks.meshface.flame2023.flame import FlameHead
from networks.meshface.textures.disp_decoder import DispDecoder
from networks.meshface.mesh_renderer.mesh_renderer import NVDiffRenderer
from networks.meshface.neural2rgb.lpe import LPE, PE
from networks.crypto import (
    ExplicitIdentityCarrier,
    GeometryIdentityCarrier,
    RegionIdentityAdapter,
    TextureCouplingEncryptor,
    TextureEncryptor,
)
from utils import (
    depth_map2normals,
    edge_loss,
    estimate_rigid,
    params_with_lr,
    ssim,
    update_lambda,
    visPositionMap,
    write_obj,
)


class MeshFaceWrapper:
    def __init__(self, cfg, move_eyes=False, xyz_cond=False, painting=False):
        self.cfg = cfg
        self.img_h, self.img_w = cfg["data.img_h"], cfg["data.img_w"]
        self.move_eyes = move_eyes
        self.xyz_cond = xyz_cond
        self.tex_ch = cfg["training.tex_ch"]
        self.buffer = {}

        self.models = {}
        self.parameters_to_train = []
        self.lr = cfg["training.learning_rate"]


        self.models["neural_texture"] = NeuralTexture(cfg).cuda()
        self.parameters_to_train += params_with_lr(
            list(self.models["neural_texture"].named_parameters()), self.lr, label="head_tex_basic"
        )


        encryptor_type = str(cfg.get("crypto.encryptor_type", "affine")).lower()
        encryptor_cls = TextureCouplingEncryptor if encryptor_type in {"coupling", "flow", "rev"} else TextureEncryptor
        encryptor_kwargs = {}
        if encryptor_cls is TextureCouplingEncryptor:
            encryptor_kwargs = {
                "num_blocks": cfg.get("crypto.coupling_blocks", 2),
                "coupling_hidden_ch": cfg.get("crypto.coupling_hidden_ch", 64),
                "coupling_cond_ch": cfg.get("crypto.coupling_cond_ch", 16),
                "coupling_scale": cfg.get("crypto.coupling_scale", 0.10),
                "coupling_shift": cfg.get("crypto.coupling_shift", 0.05),
                "coupling_work_size": cfg.get("crypto.coupling_work_size", 128),
                "target_condition_mode": cfg.get("crypto.target_condition_mode", "merge"),
                "affine_target_aware": cfg.get("crypto.target_aware_affine", True),
            }
        target_code_dim = int(cfg.get("crypto.target_code_dim", 0) or 0)
        if not bool(cfg.get("crypto.target_aware_coupling", False)):
            target_code_dim = 0
        self.encryptor = encryptor_cls(
            key_dim=cfg.get("crypto.key_dim", 512),
            feature_dim=self.tex_ch * 2,
            use_spatial=cfg.get("crypto.use_spatial", True),
            grid_size=cfg.get("crypto.grid_size", 32),
            base_ch=cfg.get("crypto.base_ch", 8),
            gamma_scale=cfg.get("crypto.gamma_scale", 0.2),
            beta_scale=cfg.get("crypto.beta_scale", 0.2),
            target_code_dim=target_code_dim,
            target_cond_scale=cfg.get("crypto.target_cond_scale", 0.35),
            **encryptor_kwargs,
        ).cuda()
        self.models["encryptor"] = self.encryptor
        self.parameters_to_train += params_with_lr(
            list(self.encryptor.named_parameters()), self.lr, label="crypto"
        )
        self.explicit_identity_carrier_enable = bool(cfg.get("crypto.explicit_identity_carrier_enable", False))
        if self.explicit_identity_carrier_enable:
            carrier_target_dim = int(cfg.get("crypto.identity_carrier_target_code_dim", target_code_dim or 512))
            self.models["explicit_identity_carrier"] = ExplicitIdentityCarrier(
                feature_dim=cfg.get("training.tex_ch", 3) * 2,
                target_code_dim=carrier_target_dim,
                hidden_dim=cfg.get("crypto.identity_carrier_hidden_dim", 192),
                num_basis=cfg.get("crypto.identity_carrier_num_basis", 10),
                scale=cfg.get("crypto.identity_carrier_scale", 0.035),
                basis_version=cfg.get("crypto.identity_carrier_basis_version", "legacy"),
            ).cuda()
            self.parameters_to_train += params_with_lr(
                list(self.models["explicit_identity_carrier"].named_parameters()),
                self.lr,
                label="crypto_identity_carrier",
            )
        self.region_identity_adapter_enable = bool(cfg.get("crypto.region_identity_adapter_enable", False))
        if self.region_identity_adapter_enable:
            region_target_dim = int(cfg.get("crypto.region_identity_adapter_target_code_dim", target_code_dim or 512))
            self.models["region_identity_adapter"] = RegionIdentityAdapter(
                feature_dim=cfg.get("training.tex_ch", 3) * 2,
                target_code_dim=region_target_dim,
                hidden_dim=cfg.get("crypto.region_identity_adapter_hidden_dim", 256),
                scale=cfg.get("crypto.region_identity_adapter_scale", 0.028),
            ).cuda()
            self.parameters_to_train += params_with_lr(
                list(self.models["region_identity_adapter"].named_parameters()),
                self.lr,
                label="crypto_region_identity_adapter",
            )
        self.models["dynamic_texture"] = DynamicDecoder(cfg).cuda()
        self.parameters_to_train += params_with_lr(
            list(self.models["dynamic_texture"].named_parameters()), self.lr, label="head_tex_dynamic"
        )

        self.models["view_texture"] = ViewDecoder(cfg).cuda()
        self.parameters_to_train += params_with_lr(
            list(self.models["view_texture"].named_parameters()), self.lr, label="head_tex_view"
        )


        self.flame_dec = FlameHead(cfg).cuda()

        self.geometry_identity_carrier_enable = bool(cfg.get("crypto.geometry_identity_carrier_enable", False))
        if self.geometry_identity_carrier_enable:
            geo_target_dim = int(cfg.get("crypto.geometry_identity_carrier_target_code_dim", target_code_dim or 512))
            self.models["geometry_identity_carrier"] = GeometryIdentityCarrier(
                target_code_dim=geo_target_dim,
                hidden_dim=cfg.get("crypto.geometry_identity_carrier_hidden_dim", 192),
                scale=cfg.get("crypto.geometry_identity_carrier_scale", 0.0012),
                max_norm=cfg.get("crypto.geometry_identity_carrier_max_norm", 0.0025),
                structure_scale=cfg.get("crypto.geometry_identity_structure_scale", 0.0),
                structure_max_norm=cfg.get("crypto.geometry_identity_structure_max_norm", 0.0),
                structure_axis_scale=(
                    cfg.get("crypto.geometry_identity_structure_axis_x", 1.0),
                    cfg.get("crypto.geometry_identity_structure_axis_y", 0.72),
                    cfg.get("crypto.geometry_identity_structure_axis_z", 0.55),
                ),
            ).cuda()
            self.parameters_to_train += params_with_lr(
                list(self.models["geometry_identity_carrier"].named_parameters()),
                self.lr,
                label="crypto_geometry_identity_carrier",
            )


        self.models["disp_decoder"] = DispDecoder(cfg, eyes=self.move_eyes).cuda()
        self.parameters_to_train += params_with_lr(
            list(self.models["disp_decoder"].named_parameters()), self.lr, label="head_geo"
        )


        self.head_rasterizer = NVDiffRenderer(cfg)


        pe_cfg = {
            "input_dims": 2,
            "num_freqs": cfg["training.pe.num_freqs"],
            "periodic_fns": [torch.sin, torch.cos],
            "log_sampling": cfg["training.pe.log_sampling"],
            "include_input": cfg["training.pe.include_input"],
        }
        pe_module = globals()[cfg["training.pe"]]
        self.models["pe"] = pe_module(pe_cfg).cuda()
        pe_dim = self.models["pe"].out_dim

        self.tex_ch = self.tex_ch + 3 + pe_dim
        self.models["head_mlp"] = PixelDecoder(cin=self.tex_ch + 1, pe_dim=pe_dim, xyz_cond=self.xyz_cond).cuda()

        self.parameters_to_train += params_with_lr(
            list(self.models["pe"].named_parameters()), self.lr, label="head_tex_pe"
        )

        scale = 0.01 if painting else 1.0
        self.parameters_to_train += params_with_lr(
            list(self.models["head_mlp"].named_parameters()), self.lr * scale, label="head_tex_mlp"
        )


        self.pair_adapter_enable = bool(cfg.get("crypto.pair_adapter_enable", False))
        self.pair_adapter_feat_dim = int(cfg.get("training.tex_ch", 3))
        self.pair_adapter_cond_dim = int(cfg.get("crypto.pair_cond_dim", cfg.get("crypto.key_dim", 512) + 2))
        if self.pair_adapter_enable:
            pair_hid = int(cfg.get("crypto.pair_adapter_hidden_dim", 256))
            self.models["pair_adapter"] = nn.Sequential(
                nn.Linear(self.pair_adapter_cond_dim, pair_hid),
                nn.SiLU(inplace=True),
                nn.Linear(pair_hid, pair_hid),
                nn.SiLU(inplace=True),
                nn.Linear(pair_hid, self.pair_adapter_feat_dim * 2),
            ).cuda()

            nn.init.zeros_(self.models["pair_adapter"][-1].weight)
            nn.init.zeros_(self.models["pair_adapter"][-1].bias)
            self.parameters_to_train += params_with_lr(
                list(self.models["pair_adapter"].named_parameters()), self.lr, label="crypto_pair_adapter"
            )

        self._init_data()


        self.all_lambdas = {}
        prelen = len("training.lambda_")
        for k, v in cfg.items():
            if "lambda" not in k or "lambda_update_list" in k:
                continue
            self.all_lambdas[k[prelen:]] = v

    def set_train(self):
        for m in self.models.values():
            m.train()

    def set_eval(self):
        for m in self.models.values():
            m.eval()

    def get_model(self, key):
        return self.models[key]

    def get_optim_params(self):
        return self.parameters_to_train

    def _build_latent_masks(self, channels, device, dtype):
        """Build channel masks for z_id / z_nat disentanglement."""
        if channels <= 1:
            return None, None
        if not bool(self.cfg.get("crypto.z_split_enable", False)):
            return None, None

        id_channels = int(self.cfg.get("crypto.z_id_channels", 0))
        if id_channels <= 0:
            id_ratio = float(self.cfg.get("crypto.z_id_ratio", 0.58))
            id_ratio = min(max(id_ratio, 0.05), 0.95)
            id_channels = int(round(channels * id_ratio))
        id_channels = min(max(id_channels, 1), channels - 1)

        id_mask = torch.zeros((1, channels, 1, 1), device=device, dtype=dtype)
        id_mask[:, :id_channels, :, :] = 1.0
        nat_mask = 1.0 - id_mask
        return id_mask, nat_mask

    def _build_identity_carrier_delta(self, z_id, target_code):
        if (
            (not self.explicit_identity_carrier_enable)
            or ("explicit_identity_carrier" not in self.models)
            or z_id is None
            or target_code is None
        ):
            return None
        if bool(self.cfg.get("crypto.identity_carrier_detach_code", True)):
            target_code = target_code.detach()
        return self.models["explicit_identity_carrier"](z_id, target_code)

    def _build_region_identity_delta(self, z_id, target_code):
        if (
            (not self.region_identity_adapter_enable)
            or ("region_identity_adapter" not in self.models)
            or z_id is None
            or target_code is None
        ):
            return None
        if bool(self.cfg.get("crypto.region_identity_adapter_detach_code", True)):
            target_code = target_code.detach()
        return self.models["region_identity_adapter"](z_id, target_code)

    def _geometry_identity_phase(self):
        start = int(self.cfg.get("crypto.geometry_identity_carrier_start_step", 0))
        ramp = max(int(self.cfg.get("crypto.geometry_identity_carrier_ramp_steps", 1)), 1)
        step = int(getattr(self, "crypto_global_step", 0))
        if step < start:
            return 0.0
        return min(max(float(step - start) / float(ramp), 0.0), 1.0)

    def _geometry_identity_allow_mask(self, device, dtype):
        num_verts = int(self.flame_dec.v_template.shape[0])
        mask = torch.zeros(num_verts, device=device, dtype=dtype)
        body_parts = self.flame_dec.get_body_parts()
        include_keys = ("face", "forehead", "nose", "mouth", "mouthnlips", "lips")
        for key in include_keys:
            if key in body_parts:
                idx = body_parts[key].to(device=device, dtype=torch.long)
                mask[idx] = 1.0
        if float(mask.max().item()) <= 0.0:
            mask.fill_(1.0)


        exclude_keys = (
            "scalp",
            "neck",
            "static_neck",
            "backneck",
            "left_ear",
            "right_ear",
            "left_eyeball",
            "right_eyeball",
            "left_eyeball_front",
            "right_eyeball_front",
            "eye_region",
            "left_eye_region",
            "right_eye_region",
            "left_inner_eye_region",
            "right_inner_eye_region",
            "left_eye_lid",
            "right_eye_lid",
        )
        for key in exclude_keys:
            if key in body_parts:
                idx = body_parts[key].to(device=device, dtype=torch.long)
                mask[idx] = 0.0
        return mask

    def _build_geometry_identity_delta(self, verts, target_code, mode):
        if (
            (not self.geometry_identity_carrier_enable)
            or ("geometry_identity_carrier" not in self.models)
            or verts is None
            or target_code is None
            or mode != "encrypt"
            or (not bool(self.cfg.get("crypto.enable_geo_crypto", False)))
        ):
            return None
        phase = self._geometry_identity_phase()
        if phase <= 0.0:
            return None
        if bool(self.cfg.get("crypto.geometry_identity_carrier_detach_code", True)):
            target_code = target_code.detach()
        allow_mask = self._geometry_identity_allow_mask(verts.device, verts.dtype)
        return self.models["geometry_identity_carrier"](
            verts,
            target_code,
            self.flame_dec.verts_uvs,
            allow_mask=allow_mask,
            strength=phase,
        )

    def _flame_delta_warp_phase(self):
        start = int(self.cfg.get("crypto.flame_delta_warp_start_step", 0))
        ramp = max(int(self.cfg.get("crypto.flame_delta_warp_ramp_steps", 1)), 1)
        step = int(getattr(self, "crypto_global_step", 0))
        if step < start:
            return 0.0
        return min(max(float(step - start) / float(ramp), 0.0), 1.0)

    def _fit_target_flame_shape(self, target_flame_shape, batch_size, device, dtype):
        if target_flame_shape is None:
            return None
        if not torch.is_tensor(target_flame_shape):
            target_flame_shape = torch.as_tensor(target_flame_shape)
        target_flame_shape = target_flame_shape.to(device=device, dtype=dtype)
        if target_flame_shape.dim() == 1:
            target_flame_shape = target_flame_shape.unsqueeze(0)
        if target_flame_shape.shape[0] == batch_size:
            return target_flame_shape
        if target_flame_shape.shape[0] == 1:
            return target_flame_shape.expand(batch_size, -1)
        reps = (batch_size // target_flame_shape.shape[0]) + 1
        return target_flame_shape.repeat(reps, 1)[:batch_size]

    def _flame_delta_warp_mask(self, device, dtype):
        allow_mask = self._geometry_identity_allow_mask(device, dtype)
        verts_uvs = self.flame_dec.verts_uvs.to(device=device)
        u = verts_uvs[:, 0].float() * 2.0 - 1.0
        v = verts_uvs[:, 1].float() * 2.0 - 1.0

        def gaussian(cx, cy, sx, sy):
            return torch.exp(-0.5 * (((u - cx) / sx) ** 2 + ((v - cy) / sy) ** 2))


        mask = torch.maximum(
            gaussian(0.00, -0.12, 0.26, 0.36),
            gaussian(0.00, 0.32, 0.36, 0.22),
        )
        cheek = torch.maximum(
            gaussian(-0.38, 0.06, 0.36, 0.40),
            gaussian(0.38, 0.06, 0.36, 0.40),
        )
        mask = torch.maximum(mask, 0.72 * cheek)
        support = gaussian(0.00, 0.10, 0.58, 0.42)
        mask = torch.maximum(mask, 0.45 * support)
        mask = mask * allow_mask.float()
        mask = mask / mask.amax().clamp_min(1.0e-6)
        power = float(self.cfg.get("crypto.flame_delta_warp_mask_power", 1.15))
        if power != 1.0:
            mask = torch.clamp(mask, min=0.0, max=1.0).pow(max(power, 1.0e-6))
        return mask.to(dtype=dtype)

    def _build_flame_delta_warp(self, source_flame_verts, flame_params, target_flame_shape, mode):
        if (
            (not bool(self.cfg.get("crypto.flame_delta_warp_enable", False)))
            or source_flame_verts is None
            or target_flame_shape is None
            or mode != "encrypt"
            or (not bool(self.cfg.get("crypto.enable_geo_crypto", False)))
        ):
            return None
        phase = self._flame_delta_warp_phase()
        if phase <= 0.0:
            return None

        batch_size = source_flame_verts.shape[0]
        target_shape = self._fit_target_flame_shape(
            target_flame_shape,
            batch_size,
            source_flame_verts.device,
            source_flame_verts.dtype,
        )
        if target_shape is None:
            return None

        target_params = {}
        for key, value in flame_params.items():
            if key == "shape":
                target_params[key] = target_shape
            else:
                target_params[key] = value.detach()

        with torch.no_grad():
            target_flame_verts, _, _ = self.flame_forward(target_params)
        delta = target_flame_verts.detach() - source_flame_verts.detach()

        mask = self._flame_delta_warp_mask(source_flame_verts.device, source_flame_verts.dtype)
        mask = mask.view(1, -1, 1)
        delta = delta * mask

        if bool(self.cfg.get("crypto.flame_delta_warp_remove_mean", True)):
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0e-6)
            center = delta.sum(dim=1, keepdim=True) / denom
            delta = (delta - center) * mask

        axis = torch.tensor(
            [
                float(self.cfg.get("crypto.flame_delta_warp_axis_x", 1.0)),
                float(self.cfg.get("crypto.flame_delta_warp_axis_y", 0.85)),
                float(self.cfg.get("crypto.flame_delta_warp_axis_z", 0.70)),
            ],
            device=source_flame_verts.device,
            dtype=source_flame_verts.dtype,
        ).view(1, 1, 3)
        scale = float(self.cfg.get("crypto.flame_delta_warp_scale", 0.35))
        delta = delta * axis * scale * phase

        max_norm = float(self.cfg.get("crypto.flame_delta_warp_max_norm", 0.0)) * phase
        if max_norm > 0.0:
            norm = delta.float().norm(dim=-1, keepdim=True)
            delta = delta * torch.clamp(max_norm / (norm + 1.0e-8), max=1.0).to(dtype=delta.dtype)
        return delta.to(dtype=source_flame_verts.dtype)

    def restore_models(self, state_dict, logger=None):
        for key, model in self.models.items():
            if key not in state_dict:
                if logger:
                    logger.info("[warning] {} weights are not loaded. SKIP.".format(key))
                else:
                    print("[warning] {} weights are not loaded. SKIP".format(key))
                continue

            _state_dict = {
                k.replace("module.", "") if k.startswith("module.") else k: v for k, v in state_dict[key].items()
            }

            missing_in_model = set(_state_dict.keys()) - set(model.state_dict().keys())
            missing_in_ckp = set(model.state_dict().keys()) - set(_state_dict.keys())

            if logger:
                logger.info("[MODEL_RESTORE] missing keys in %s checkpoint: %s" % (key, missing_in_ckp))
                logger.info("[MODEL_RESTORE] missing keys in %s model: %s" % (key, missing_in_model))
            else:
                print("[MODEL_RESTORE] missing keys in %s checkpoint: %s" % (key, missing_in_ckp))
                print("[MODEL_RESTORE] missing keys in %s model: %s" % (key, missing_in_model))

            try:
                model.load_state_dict(_state_dict, strict=False)
            except:
                if logger:
                    logger.info("[warning] {} weights are not loaded.".format(key))
                else:
                    print("[warning] {} weights are not loaded.".format(key))

    def update_x(self, lambda_name, step):
        return update_lambda(
            self.cfg["training.lambda_{}".format(lambda_name)],
            self.cfg["training.lambda_{}.slope".format(lambda_name)],
            self.cfg["training.lambda_{}.end".format(lambda_name)],
            step,
            self.cfg["training.lambda_{}.interval".format(lambda_name)],
        )

    def update_weights(self, step):
        update_names = self.cfg["training.lambda_update_list"]
        for k, _ in self.all_lambdas.items():
            if k in update_names:
                self.all_lambdas[k] = self.update_x(k, step)

    def _init_data(self):
        body_parts = self.flame_dec.get_body_parts()
        ex_sets = set()
        ex_sets = set.union(ex_sets, set(body_parts["left_eyeball"].tolist()))
        ex_sets = set.union(ex_sets, set(body_parts["right_eyeball"].tolist()))

        for part in self.cfg["flame.offsets_ignore_parts"]:
            if part is None:
                continue
            ex_sets = set.union(ex_sets, set(body_parts[part].tolist()))

        self.ex_indices = np.array(list(ex_sets))
        self.leye_idcs = body_parts["left_eyeball"]
        self.reye_idcs = body_parts["right_eyeball"]

        mouth_set = set()
        for key in body_parts.keys():
            if "mouth" in key:
                mouth_set = set.union(mouth_set, set(body_parts[key].tolist()))
        self.mouth_idcs = list(mouth_set)
        indices = np.arange(len(self.flame_dec.v_template))
        self._offset_indices = np.delete(indices, self.ex_indices)


        canonical_flame_params = np.load(self.cfg["data.canonical_flame_path"])
        params = {}
        for k, v in canonical_flame_params.items():
            params[k] = torch.from_numpy(v).cuda()
        params["shape"] = params["shape"][None]
        canonical_head_verts, _, _ = self.flame_forward(params)
        self.canonical_scalp = canonical_head_verts[0, body_parts["scalp"]]
        self.scalp_idcs = body_parts["scalp"]
        self.shrink_scalp_idcs = body_parts["shrink_scalp"]

    def expand_dims(self, batch_size):
        self.flame_uvcoords = (2 * self.flame_dec.verts_uvs - 1)[None, None].expand(batch_size, -1, -1, -1)
        self.flame_split_uvcoords = (2 * self.flame_dec.split_verts_uvs - 1)[None, None].expand(batch_size, -1, -1, -1)
        self.canonical_scalp_batch = self.canonical_scalp[None].expand(batch_size, -1, -1)

    def flame_forward(self, flame_params):
        b = flame_params["shape"].shape[0]
        head_verts, head_lmks = self.flame_dec(
            shape=flame_params["shape"],
            expr=flame_params["expr"],
            rotation=flame_params["rotation"],
            neck=flame_params["neck_pose"],
            jaw=flame_params["jaw_pose"],
            eyes=flame_params["eyes_pose"],
            translation=flame_params["translation"],
            zero_centered_at_root_node=False,
            static_offset=None,
        )
        head_faces_split = self.flame_dec.split_faces[None].expand(b, -1, -1)
        head_faces = self.flame_dec.faces[None].expand(b, -1, -1)
        return head_verts, head_faces, head_faces_split

    def transform_eyes(self, verts, tranform, use_R=False):
        """transform one eyeball

        Args:
            verts [B, N, 3]:
            tranform [B, 8]: _description_
        """
        if tranform is None:
            return verts

        batch_size = verts.shape[0]
        center = verts.mean(1).unsqueeze(1)
        normalized_verts = verts - center
        if use_R:
            s, R, t = tranform[:, :1], build_rotation(tranform[:, 1:5]), tranform[:, 5:]
            R_inv = R.transpose(1, 2)
        else:
            s, R, t = tranform[:, :1], torch.eye(3).unsqueeze(0).expand(batch_size, -1, -1).cuda(), tranform[:, 1:]
            R_inv = R.transpose(1, 2)

        trans_verts = (s.unsqueeze(1) * normalized_verts).bmm(R_inv) + t.unsqueeze(1)
        return trans_verts + center

    def vis_textures(self, in_texture, idx=0):
        texture = in_texture
        if len(in_texture.shape) == 4:
            texture = in_texture[idx].permute(1, 2, 0)

        assert len(texture.shape) == 3, "Support only texture with shape [H, W, C]."

        H, W, _ = texture.shape
        num_texels = H * W

        h, w = torch.linspace(0, 1, H), torch.linspace(0, 1, W)
        grid = torch.meshgrid(h, w)
        coords_uvs = torch.stack([grid[1], grid[0]], dim=-1).cuda()
        flat_uvs = coords_uvs.reshape(num_texels, -1)
        normalized_uvs = 2 * flat_uvs - 1
        uv_pe = self.PE(normalized_uvs)

        flat_tex = texture.reshape(num_texels, -1)

        neural_features = torch.cat([uv_pe, flat_tex], dim=-1)
        rgb = self.pix_dec(neural_features).reshape(H, W, -1)

        return rgb

    def render(
        self,
        viewpoint_cameras,
        flame_params,
        view_vec,
        bg_color=[1.0, 1.0, 1.0],
        use_crypto=False,
        key=None,
        mode='encrypt',
        cached_textures=None,
        cached_enc_features=None,
        return_enc_features=False,
        pair_code=None,
        target_code=None,
        target_flame_shape=None,
        branch_tag="enc",
    ):
        driving_sig = torch.cat(
            [
                flame_params["expr"],
                flame_params["rotation"],
                flame_params["neck_pose"],
                flame_params["jaw_pose"],
                flame_params["eyes_pose"],
            ],
            dim=-1,
        )

        noview = self.cfg.get("ab.noview", False)
        nodyn = self.cfg.get("ab.nodyn", False)
        nodisp = self.cfg.get("ab.nodisp", False)
        batch_size = flame_params["shape"].shape[0]
        self.expand_dims(batch_size)


        if cached_textures is not None:
            basic_tex = cached_textures["basic_tex"]

            neural_texture = cached_textures["neural_texture"].clone()
            view_tex = cached_textures.get("view_tex", None)
            dynamic_tex = cached_textures.get("dynamic_tex", None)
        else:
            basic_tex = self.models["neural_texture"]().expand(batch_size, -1, -1, -1)
            neural_texture = basic_tex.clone()
            view_tex = None
            dynamic_tex = None
            if not noview:
                view_tex = self.models["view_texture"](view_vec)
                neural_texture += view_tex
            if not nodyn:
                dynamic_tex = self.models["dynamic_texture"](driving_sig)
                neural_texture += dynamic_tex

        neural_features = torch.cat([neural_texture, basic_tex], dim=1)
        id_mask, nat_mask = self._build_latent_masks(
            neural_features.shape[1], neural_features.device, neural_features.dtype
        )

        if id_mask is None:
            z_id = neural_features
            z_nat = None
        else:
            z_id = neural_features * id_mask
            z_nat = neural_features * nat_mask


        precrypto_features_id = z_id
        enc_features = None
        identity_carrier_delta = None
        region_identity_delta = None
        if use_crypto and key is not None:
            if target_code is not None and bool(self.cfg.get("crypto.target_code_detach", True)):
                target_code = target_code.detach()
            disable_correct_inverse_decode = (
                bool(self.cfg.get("crypto.ablate_disable_correct_inverse_decode", False))
                and str(mode).lower() in ("decrypt", "decrypt_only")
                and str(branch_tag).lower() in ("dec", "ahat", "correct", "recovery")
            )
            identity_carrier_delta = self._build_identity_carrier_delta(z_id, target_code)
            region_identity_delta = self._build_region_identity_delta(z_id, target_code)
            if identity_carrier_delta is not None and id_mask is not None and identity_carrier_delta.shape[1] == z_id.shape[1]:
                identity_carrier_delta = identity_carrier_delta * id_mask
            if region_identity_delta is not None and id_mask is not None and region_identity_delta.shape[1] == z_id.shape[1]:
                region_identity_delta = region_identity_delta * id_mask
            if mode == "encrypt":
                enc_features = self.encryptor.encrypt(z_id, key, target_code=target_code)
                if identity_carrier_delta is not None:
                    enc_features = enc_features + identity_carrier_delta
                if region_identity_delta is not None:
                    enc_features = enc_features + region_identity_delta
                if id_mask is not None:
                    enc_features = enc_features * id_mask
                z_id = enc_features
            elif mode == "decrypt":
                if cached_enc_features is not None:
                    enc_in = cached_enc_features
                    if id_mask is not None and enc_in.shape[1] == z_id.shape[1]:
                        enc_in = enc_in * id_mask
                    if disable_correct_inverse_decode:
                        z_id = enc_in
                    else:
                        if identity_carrier_delta is not None and enc_in.shape == identity_carrier_delta.shape:
                            enc_in = enc_in - identity_carrier_delta
                        if region_identity_delta is not None and enc_in.shape == region_identity_delta.shape:
                            enc_in = enc_in - region_identity_delta
                        z_id = self.encryptor.decrypt(enc_in, key, target_code=target_code)
                else:
                    encrypted = self.encryptor.encrypt(z_id, key, target_code=target_code)
                    if identity_carrier_delta is not None:
                        encrypted = encrypted + identity_carrier_delta
                    if region_identity_delta is not None:
                        encrypted = encrypted + region_identity_delta
                    if id_mask is not None:
                        encrypted = encrypted * id_mask
                    if disable_correct_inverse_decode:
                        z_id = encrypted
                    else:
                        if identity_carrier_delta is not None and encrypted.shape == identity_carrier_delta.shape:
                            encrypted = encrypted - identity_carrier_delta
                        if region_identity_delta is not None and encrypted.shape == region_identity_delta.shape:
                            encrypted = encrypted - region_identity_delta
                        z_id = self.encryptor.decrypt(encrypted, key, target_code=target_code)
                if id_mask is not None:
                    z_id = z_id * id_mask
            elif mode == "decrypt_only":
                if cached_enc_features is not None:
                    enc_in = cached_enc_features
                    if id_mask is not None and enc_in.shape[1] == z_id.shape[1]:
                        enc_in = enc_in * id_mask
                    if disable_correct_inverse_decode:
                        z_id = enc_in
                    else:
                        if identity_carrier_delta is not None and enc_in.shape == identity_carrier_delta.shape:
                            enc_in = enc_in - identity_carrier_delta
                        if region_identity_delta is not None and enc_in.shape == region_identity_delta.shape:
                            enc_in = enc_in - region_identity_delta
                        z_id = self.encryptor.decrypt(enc_in, key, target_code=target_code)
                    if id_mask is not None:
                        z_id = z_id * id_mask

        neural_features = z_id if z_nat is None else (z_id + z_nat)


        head_verts, head_faces, head_faces_split = self.flame_forward(flame_params)
        rigid_transform = estimate_rigid(self.canonical_scalp_batch, head_verts[:, self.scalp_idcs])
        head_verts_flame = head_verts


        if not nodisp:
            disp_map, l_trans, r_trans = self.models["disp_decoder"](driving_sig)
            disp_map *= 0.001
            if l_trans is not None:
                l_trans[:, -3:] *= 0.001
            if r_trans is not None:
                r_trans[:, -3:] *= 0.001

            offsets = F.grid_sample(disp_map, self.flame_uvcoords, align_corners=True)[:, :, 0].permute(
                (0, 2, 1)
            )
            offsets[:, self.ex_indices] = 0.0
            head_verts_refine = head_verts_flame + offsets


            head_verts_refine[:, self.leye_idcs] = self.transform_eyes(head_verts_refine[:, self.leye_idcs], l_trans)
            head_verts_refine[:, self.reye_idcs] = self.transform_eyes(head_verts_refine[:, self.reye_idcs], r_trans)
        else:
            head_verts_refine = head_verts_flame


        geo_shift = torch.tensor(0.0, device=head_verts_refine.device)
        geo_dec_residual = torch.tensor(0.0, device=head_verts_refine.device)
        geo_delta = None
        flame_warp_delta = None
        flame_warp_shift = torch.tensor(0.0, device=head_verts_refine.device)
        visible_geo_delta = None
        if use_crypto and key is not None:
            flame_warp_delta = self._build_flame_delta_warp(
                head_verts_flame,
                flame_params,
                target_flame_shape,
                mode,
            )
            if flame_warp_delta is not None:
                head_verts_refine = head_verts_refine + flame_warp_delta
                visible_geo_delta = flame_warp_delta
                flame_warp_shift = flame_warp_delta.float().norm(dim=-1).mean()
            geo_delta = self._build_geometry_identity_delta(head_verts_refine, target_code, mode)
            if geo_delta is not None:
                head_verts_refine = head_verts_refine + geo_delta
                visible_geo_delta = geo_delta if visible_geo_delta is None else visible_geo_delta + geo_delta
            if visible_geo_delta is not None:
                geo_shift = visible_geo_delta.float().norm(dim=-1).mean()


        if self.cfg.get("crypto.recompute_rigid_after_geo", True):
            rigid_transform = estimate_rigid(self.canonical_scalp_batch, head_verts_refine[:, self.scalp_idcs])


        head_verts_split = torch.cat([head_verts_refine, head_verts_refine[:, self.flame_dec.extra_verts_ids]], dim=1)

        head_latent_li = []
        if self.xyz_cond:
            head_latent_li = [head_verts_split]
        head_latent = torch.cat(head_latent_li + [self.flame_split_uvcoords[:, 0]], dim=-1)


        raster_in = [head_verts_split, head_faces_split[0], viewpoint_cameras, head_latent, bg_color]
        rasterized_face = self.head_rasterizer.render_from_camera(*raster_in)
        rasterized_face["neural_features"] = neural_features
        rasterized_face["neural_features_id"] = z_id
        rasterized_face["neural_features_nat"] = z_nat
        if pair_code is not None:
            if bool(self.cfg.get("crypto.pair_adapter_detach_code", True)):
                pair_code = pair_code.detach()
            rasterized_face["pair_code"] = pair_code
        rasterized_face["pair_adapter_enable"] = (
            bool(self.cfg.get("crypto.pair_adapter_enable", False))
            and bool(self.cfg.get("crypto.pair_adapter_apply_on_encrypt_only", True))
            and mode == "encrypt"
        ) or (
            bool(self.cfg.get("crypto.pair_adapter_enable", False))
            and (not bool(self.cfg.get("crypto.pair_adapter_apply_on_encrypt_only", True)))
        )
        rasterized_face["pair_adapter_mode"] = mode
        rasterized_face["pair_branch_tag"] = branch_tag
        rasterized_face["geo_shift"] = geo_shift
        rasterized_face["geo_dec_residual"] = geo_dec_residual
        rasterized_face["flame_warp_shift"] = flame_warp_shift
        rasterized_face["head_verts_refine"] = head_verts_refine
        rasterized_face["head_verts_flame"] = head_verts_flame
        if geo_delta is not None:
            rasterized_face["geo_delta"] = geo_delta
        if flame_warp_delta is not None:
            rasterized_face["flame_warp_delta"] = flame_warp_delta
        if identity_carrier_delta is not None:
            rasterized_face["identity_carrier_delta"] = identity_carrier_delta
        if region_identity_delta is not None:
            rasterized_face["region_identity_delta"] = region_identity_delta
        if precrypto_features_id is not None:
            rasterized_face["precrypto_features_id"] = precrypto_features_id
        if return_enc_features:
            rasterized_face["enc_features"] = enc_features


        self.buffer = {
            "head_verts_refine": head_verts_refine,
            "head_verts_flame": head_verts_flame,
            "head_face_ids": rasterized_face["face_id"],
            "head_face_bw": rasterized_face["face_bw"],
            "head_face_uvs": self.flame_dec.vertex_uvs[self.flame_dec.faces_uvs],
            "head_faces": head_faces,
            "basic_tex": basic_tex,
            "dynamic_tex": dynamic_tex if not nodyn else None,
            "view_tex": view_tex if not noview else None,
            "neural_texture": neural_texture,
            "neural_features_id": z_id,
            "neural_features_nat": z_nat,
            "disp_map": disp_map if not nodisp else None,
            "geo_delta": geo_delta,
            "flame_warp_delta": flame_warp_delta,
        }

        return rasterized_face, rigid_transform

    def _apply_pair_adapter_valid(self, valid_tex, valid_batch_idx, pair_code, strength=1.0):
        if (
            (not self.pair_adapter_enable)
            or ("pair_adapter" not in self.models)
            or pair_code is None
            or valid_batch_idx is None
            or valid_tex is None
            or valid_tex.numel() == 0
        ):
            return valid_tex

        if pair_code.dim() == 1:
            pair_code = pair_code.unsqueeze(0)
        pair_code = pair_code.float()
        B = int(valid_batch_idx.max().item()) + 1 if valid_batch_idx.numel() > 0 else pair_code.shape[0]
        if pair_code.shape[0] == 1 and B > 1:
            pair_code = pair_code.expand(B, -1)
        if pair_code.shape[0] < B:
            reps = (B // pair_code.shape[0]) + 1
            pair_code = pair_code.repeat(reps, 1)[:B]
        elif pair_code.shape[0] > B:
            pair_code = pair_code[:B]

        cond_dim = self.pair_adapter_cond_dim
        if pair_code.shape[-1] < cond_dim:
            pad = torch.zeros((pair_code.shape[0], cond_dim - pair_code.shape[-1]), device=pair_code.device, dtype=pair_code.dtype)
            pair_code = torch.cat([pair_code, pad], dim=-1)
        elif pair_code.shape[-1] > cond_dim:
            pair_code = pair_code[:, :cond_dim]

        style = self.models["pair_adapter"](pair_code)
        gamma, beta = torch.chunk(style, 2, dim=-1)
        g_scale = float(self.cfg.get("crypto.pair_adapter_gamma_scale", 0.12))
        b_scale = float(self.cfg.get("crypto.pair_adapter_beta_scale", 0.10))
        strength = float(strength)
        gamma = 1.0 + (g_scale * strength) * torch.tanh(gamma)
        beta = (b_scale * strength) * torch.tanh(beta)

        idx = valid_batch_idx.long()
        gamma_v = gamma.index_select(0, idx)
        beta_v = beta.index_select(0, idx)
        C = valid_tex.shape[-1]
        if gamma_v.shape[-1] > C:
            gamma_v = gamma_v[:, :C]
            beta_v = beta_v[:, :C]
        elif gamma_v.shape[-1] < C:
            pad_c = C - gamma_v.shape[-1]
            gamma_v = torch.cat([gamma_v, torch.ones((gamma_v.shape[0], pad_c), device=gamma_v.device, dtype=gamma_v.dtype)], dim=-1)
            beta_v = torch.cat([beta_v, torch.zeros((beta_v.shape[0], pad_c), device=beta_v.device, dtype=beta_v.dtype)], dim=-1)

        return valid_tex * gamma_v + beta_v

    def neural2rgb(
        self,
        neural_features,
        valid,
        decoder_role="main",
        region_core_valid=None,
        region_transition_valid=None,
    ):
        """Decode neural image to RGB image

        Args:
            neural_features: Nx15, N is the num of valid pixels.
            valid:
        """
        B, H, W = valid.shape
        colors = self.models["head_mlp"](neural_features)


        rgb = torch.ones((B, H, W, 3), device=colors.device, dtype=colors.dtype)
        rgb[valid] = colors

        return rgb

    def feats2rgbs(
        self,
        valid_xyz,
        valid_uv,
        valid_tex,
        valid_mask,
        valid_batch_idx=None,
        pair_code=None,
        pair_strength=1.0,
        decoder_role="main",
        region_core_valid=None,
        region_transition_valid=None,
    ):
        apply_pair = (
            self.pair_adapter_enable
            and pair_code is not None
            and pair_strength > 0.0
            and (
                decoder_role in ("main", "id")
                or bool(self.cfg.get("crypto.pair_adapter_apply_to_nat", False))
            )
        )
        if apply_pair:
            valid_tex = self._apply_pair_adapter_valid(valid_tex, valid_batch_idx, pair_code, strength=pair_strength)
        uv_pe = self.models["pe"](valid_uv)
        rasterized_features = torch.cat([valid_xyz, uv_pe, valid_tex], dim=-1)
        rendered_face = self.neural2rgb(
            rasterized_features,
            valid=valid_mask,
            decoder_role=decoder_role,
            region_core_valid=region_core_valid,
            region_transition_valid=region_transition_valid,
        )

        return rendered_face

    def get_lambda(self, key):
        return self.all_lambdas.get(key, 0.0)

    def compute_losses(self, outputs, gt_img, gt_head, gt_depth, hair_mask, head_mask, step):
        batch_size = gt_img.shape[0]

        head_verts_refine = self.buffer["head_verts_refine"]
        head_verts_flame = self.buffer["head_verts_flame"]
        head_face_ids = self.buffer["head_face_ids"]
        head_faces = self.buffer["head_faces"]

        render_head = outputs["render_face"]
        render_basic_head = outputs["render_basic_face"]
        head_depth = outputs["head_depth"]


        nodipho = self.cfg.get("ab.nodipho", False)

        assert render_head is not None, "Must render facial mesh. Please check and retry."

        self.update_weights(step)
        pred_mesh = Meshes(verts=head_verts_refine, faces=head_faces)


        head_loss = torch.linalg.norm(render_head - gt_head, dim=-1).mean()
        basic_head_loss = torch.linalg.norm(render_basic_head - gt_head, dim=-1).mean()


        if self.get_lambda("ssim") > 0:
            head_ssim_loss = 1.0 - ssim(render_head.permute((0, 3, 1, 2)), gt_head.permute((0, 3, 1, 2)))
            basic_head_ssim_loss = 1.0 - ssim(render_basic_head.permute((0, 3, 1, 2)), gt_head.permute((0, 3, 1, 2)))
        else:
            head_ssim_loss = torch.tensor(0.0).cuda()
            basic_head_ssim_loss = torch.tensor(0.0).cuda()


        head_supervise_mask = torch.zeros_like(head_mask).cuda()
        for i in range(batch_size):
            nonfacial_face_ids = set(head_face_ids[i, ~(head_mask[i].bool())].tolist())
            facial_face_ids = set(head_face_ids[i, head_mask[i].bool()].tolist())
            seams_face_ids = set.intersection(nonfacial_face_ids, facial_face_ids)
            if -1 in seams_face_ids:
                seams_face_ids.remove(-1)
            seams_mask = torch.isin(head_face_ids[i], torch.tensor(list(seams_face_ids)).cuda())
            head_supervise_mask[i] = head_mask[i] * ~seams_mask

        gt_head_depth = gt_depth * head_supervise_mask
        head_depth_mask = torch.abs(head_depth - gt_head_depth) < self.cfg["training.depth_thres"]
        head_depth_loss = torch.abs((head_depth - gt_head_depth) * head_depth_mask).mean()

        head_normal = depth_map2normals(head_depth)
        gt_head_normal = depth_map2normals(gt_head_depth)
        head_normal_loss = torch.linalg.norm((head_normal - gt_head_normal) * head_depth_mask[..., None], dim=-1).mean()


        mesh_normals_loss = mesh_normal_consistency(pred_mesh)
        mesh_edge_loss = edge_loss(head_verts_flame, pred_mesh, v_filter=self.mouth_idcs)
        mesh_laplacian_loss = mesh_laplacian_smoothing(pred_mesh, method="cot")


        center = head_verts_flame[:, self.scalp_idcs].mean(dim=1, keepdim=True).detach()
        mesh_verts_scale = torch.tensor(0.0).cuda()
        for i in range(batch_size):
            scalp_face_ids = head_face_ids[i, hair_mask[i].bool()]
            valid = scalp_face_ids > -1
            if valid.shape[0] == 0:
                continue
            scalp_vert_ids = list(
                set(head_faces[i, scalp_face_ids[valid]].reshape(-1).tolist() + self.shrink_scalp_idcs.tolist())
            )
            mesh_verts_scale += torch.linalg.norm(
                head_verts_refine[i, scalp_vert_ids] - center[i], dim=-1
            ).mean()
        mesh_verts_scale /= batch_size

        loss_head = (
            self.get_lambda("rgb.head") * head_loss
            + self.get_lambda("ssim") * head_ssim_loss
            + self.get_lambda("depth.head") * head_depth_loss
            + self.get_lambda("normal.head") * head_normal_loss
            + self.get_lambda("mesh.normal") * mesh_normals_loss
            + self.get_lambda("mesh.edges") * mesh_edge_loss
            + self.get_lambda("mesh.laplacian") * mesh_laplacian_loss
            + self.get_lambda("mesh.verts_scale") * mesh_verts_scale
        )
        loss_dipho = (
            3 * self.get_lambda("rgb.head") * basic_head_loss + 3 * self.get_lambda("ssim") * basic_head_ssim_loss
        )

        loss_dict = {
            "loss_pho/rgb.head": head_loss,
            "loss_pho/rgb.basic_head": basic_head_loss,
            "loss_geo/depth.head": head_depth_loss,
            "loss_geo/normal.head": head_normal_loss,
            "loss_pho/ssim.head": head_ssim_loss,
            "loss_reg/mesh.laplacian": mesh_laplacian_loss,
            "loss_reg/mesh.normal": mesh_normals_loss,
            "loss_reg/mesh.edges": mesh_edge_loss,
            "loss_reg/mesh.vscale": mesh_verts_scale,
        }

        loss = loss_head.clone()
        if not nodipho:
            loss += loss_dipho


        self.buffer["gt_head"] = gt_head
        self.buffer["gt_depth"] = gt_depth
        self.buffer["head_depth_mask"] = head_depth_mask

        return loss, loss_dict

    def visualize(self, savedir, outputs, step):
        white_img = np.ones((self.img_h, self.img_w, 3)).astype(np.float32)


        savepath = os.path.join(savedir, "headmask_it{}.png".format(step))
        raster_headmask = (
            white_img
            if outputs["raster_headmask"] is None
            else outputs["raster_headmask"][0, ..., None].detach().cpu().numpy().repeat(3, axis=-1)
        )
        cv2.imwrite(savepath, raster_headmask * 255)


        savepath = os.path.join(savedir, "headgt_it{}.png".format(step))
        gt_head = self.buffer["gt_head"][0].detach().cpu().numpy()
        cv2.imwrite(savepath, gt_head * 255)


        savepath = os.path.join(savedir, "head_it{}.png".format(step))
        render_head = outputs["render_face"][0].detach().cpu().numpy()
        cv2.imwrite(savepath, render_head * 255)


        savepath = os.path.join(savedir, "head_depthmask_it{}.png".format(step))
        head_depth_mask = self.buffer["head_depth_mask"][0].int()
        head_depth_mask[head_depth_mask == 0] = 2
        head_depth_mask[outputs["head_depth"][0] == 0] = 0
        head_depth_mask = head_depth_mask.detach().cpu().numpy()
        colored_mask = np.ones((head_depth_mask.shape[0], head_depth_mask.shape[1], 3), dtype=np.float32)
        colored_mask[head_depth_mask == 1] = np.array([0.0, 0.8, 0.0])
        colored_mask[head_depth_mask == 2] = np.array([0.0, 0.0, 0.8])
        cv2.imwrite(savepath, colored_mask * 255)


        head_depth = outputs["head_depth"]
        head_normal = (depth_map2normals(head_depth)[0].detach().cpu().numpy() + 1) / 2.0
        gt_head_normal = (depth_map2normals(self.buffer["gt_depth"])[0].detach().cpu().numpy() + 1) / 2.0
        savepath = os.path.join(savedir, "head_normal_it{}.png".format(step))
        cv2.imwrite(savepath, head_normal[..., ::-1] * 255)
        savepath = os.path.join(savedir, "gt_head_normal_it{}.png".format(step))
        cv2.imwrite(savepath, gt_head_normal[..., ::-1] * 255)


        savepath = os.path.join(savedir, "geomap_it{}.png".format(step))
        head_geomap = outputs["head_geomap"][0].detach().cpu().numpy()
        cv2.imwrite(savepath, head_geomap * 255)

        if step % 5000 == 0:

            obj_path = os.path.join(self.cfg["local_workspace"], "mesh_with_offsets_it{}.obj".format(step))
            write_obj(obj_path, self.buffer["head_verts_refine"][0], self.buffer["head_faces"][0] + 1)

        return {
            "raster_headmask": raster_headmask,
            "gt_head": gt_head,
            "render_head": render_head,
            "colored_mask": colored_mask,
            "head_normal": head_normal,
            "gt_head_normal": gt_head_normal,
            "head_geomap": head_geomap,
        }

    def visualize_textures(self, savedir, step):

        savepath = os.path.join(savedir, "basictex_it{}.png".format(step))
        basic_tex = visPositionMap(savepath, self.buffer["basic_tex"][0, -3:].permute((1, 2, 0)).detach().cpu().numpy())
        dynamic_tex, view_tex = np.ones((1024, 1024, 3)), np.ones((1024, 1024, 3))
        if self.buffer["dynamic_tex"] is not None:
            savepath = os.path.join(savedir, "dynamictex_it{}.png".format(step))
            dynamic_tex = visPositionMap(
                savepath, self.buffer["dynamic_tex"][0, -3:].permute((1, 2, 0)).detach().cpu().numpy()
            )
        if self.buffer["view_tex"] is not None:
            savepath = os.path.join(savedir, "viewtex_it{}.png".format(step))
            view_tex = visPositionMap(
                savepath, self.buffer["view_tex"][0, -3:].permute((1, 2, 0)).detach().cpu().numpy()
            )
        savepath = os.path.join(savedir, "neutex_it{}.png".format(step))
        neural_texture = visPositionMap(
            savepath, self.buffer["neural_texture"][0, -3:].permute((1, 2, 0)).detach().cpu().numpy()
        )
        if self.buffer["disp_map"] is not None:
            savepath = os.path.join(savedir, "dispmap_it{}.png".format(step))
            visPositionMap(savepath, self.buffer["disp_map"][0].permute((1, 2, 0)).detach().cpu().numpy())

        savepath = os.path.join(savedir, "maps_it{}.png".format(step))
        maps = np.concatenate([basic_tex, view_tex, dynamic_tex, neural_texture], axis=1)
        cv2.imwrite(savepath, maps)

    def save_mesh(self, savepath):
        write_obj(savepath, self.buffer["head_verts_refine"][0], self.buffer["head_faces"][0] + 1)

    def state_dict(self):
        state_dict = {}
        for k, m in self.models.items():
            model_dict = m.state_dict()
            state_dict[k] = model_dict

        return state_dict
