import os
import re
from copy import deepcopy

import cv2
import numpy as np
import torch
import torch.nn.functional as F


torch.backends.cudnn.enabled = False

from dataset.cameras import Camera
from networks.meshface.facewrapper import MeshFaceWrapper
from networks.crypto import KeyNet, RegionIdentityCarrier
from eval.arcface_wrapper import ArcFaceWrapper
from keyavatar_core.kornia_ops import dilation, erosion, gaussian_blur2d
from keyavatar_core.null_hair import NullHairWrapper
from keyavatar_core.crypto_helpers import CryptoHelperMixin
from keyavatar_core.crypto_losses import CryptoLossMixin
from utils import (
    AverageMeter, CUDA_Timer, color_mask, directory, img2mask, params_with_lr, restore_model, ssim, update_lambda, visimg
)


class JointTrainer(CryptoLossMixin, CryptoHelperMixin):
    @staticmethod
    def _latest_numbered_checkpoint(workspace):
        """Return the latest checkpoint_XXXXXXXXXXXX.pth in a workspace."""
        if not workspace or not os.path.isdir(workspace):
            return None
        candidates = []
        for fname in os.listdir(workspace):
            match = re.match(r"^checkpoint_(\d{12})\.pth$", fname)
            if match is None:
                continue
            path = os.path.join(workspace, fname)
            if os.path.isfile(path):
                candidates.append((int(match.group(1)), path))
        if not candidates:
            return None
        return max(candidates, key=lambda item: item[0])[1]

    @classmethod
    def _resolve_checkpoint_path(cls, config):
        """Prefer local resume checkpoints before falling back to pretrain."""
        workspace = config.get("local_workspace", "")
        local_latest = os.path.join(workspace, "checkpoint_latest.pth")
        local_numbered = cls._latest_numbered_checkpoint(workspace)
        has_local = os.path.exists(local_latest) or (local_numbered is not None)

        if has_local and bool(config.get("training.fail_on_workspace_resume", False)):
            raise RuntimeError(
                "[CHECKPOINT] Local workspace checkpoint exists but "
                "training.fail_on_workspace_resume=true: "
                f"workspace={workspace}. Use a new VERSION_PREFIX/workspace, "
                "delete the old run intentionally, or set the flag false for an explicit resume."
            )
        if not bool(config.get("training.allow_workspace_resume", True)):
            return config.get("training.pretrained_checkpoint_path", ""), False, "pretrained (workspace resume disabled)"

        if os.path.exists(local_latest) and local_numbered is not None:


            if os.path.getmtime(local_latest) >= os.path.getmtime(local_numbered):
                return local_latest, True, "local latest"
            return local_numbered, True, "local numbered"
        if os.path.exists(local_latest):
            return local_latest, True, "local latest"
        if local_numbered is not None:
            return local_numbered, True, "local numbered"
        return config.get("training.pretrained_checkpoint_path", ""), False, "pretrained"

    def __init__(self, config, logger, spatial_lr_scale, all_flame_params=None, painting=False, is_val=False):


        self.config = config
        self.neural = config.get("training.neural_texture", True)
        self.img_h, self.img_w = config["data.img_h"], config["data.img_w"]
        self.rate_h, self.rate_w = self.img_h / 802.0, self.img_w / 550.0
        self.rate = min(self.rate_h, self.rate_w)
        self.nan_detect = False
        self.is_val = is_val
        self._in_eval = False
        self.spatial_lr_scale = spatial_lr_scale
        self.lr = config["training.learning_rate"]
        self.alter_hair = False
        self.stages = list(config["training.stages"])
        if self.stages != ["crypto"]:
            raise ValueError(
                "KeyAvatar reproducible release supports only the paper mainline "
                "training.stages=['crypto']."
            )
        config["training.stages_epoch"] = (
            [] if None in config["training.stages_epoch"] else config["training.stages_epoch"]
        )
        self.stages_epoch = [0] + config["training.stages_epoch"] + [1e10]
        assert (
            len(self.stages_epoch) - len(self.stages)
        ) >= -1, (
            "[ERROR] The length of 'training.stages_epoch' should be larger than the length of 'training.stages' - 1."
        )
        if bool(config.get("pipe.use_hair", False)):
            raise ValueError("KeyAvatar mainline requires pipe.use_hair=false; MeGA hair rendering was removed.")

        self.xyz_cond = config.get("flame.xyz_cond", False)
        self.move_eyes = config.get("flame.move_eyes", False)

        self.parameters_to_train = []
        self._init_nets(painting)


        self.optimizer = torch.optim.Adam(self.parameters_to_train, eps=1e-15)
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
            self.optimizer, milestones=config["training.step"], gamma=0.1
        )
        if all_flame_params is not None:
            self.init_all_flame_params(all_flame_params)


        checkpoint_path, loaded_from_local_resume, checkpoint_source = self._resolve_checkpoint_path(config)
        if logger:
            logger.info("[CHECKPOINT] Using %s checkpoint: %s", checkpoint_source, checkpoint_path)

        self.current_epoch = 1
        self.global_step = 0
        self.stage = self.stages[0]
        self.stage_step = 0
        if checkpoint_path and os.path.exists(checkpoint_path):
            self.current_epoch, self.global_step, stage, stage_step = restore_model(
                checkpoint_path, self.hairwrapper, self.facewrapper, self.optimizer, logger
            )


            dir_name = os.path.dirname(checkpoint_path)
            opt_path = os.path.join(dir_name, "flame_params.npz")
            if os.path.exists(opt_path):
                opt_flame_params = np.load(opt_path)
                required_keys = {"shape", "expr", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "translation"}
                if required_keys.issubset(set(opt_flame_params.files)):
                    if not self.is_val:
                        self.load_all_flame_params(opt_flame_params)
                    else:
                        self.all_flame_params["shape"].data = torch.from_numpy(opt_flame_params["shape"]).cuda()
                else:
                    logger.info(
                        "Skip loading flame_params.npz (missing keys: {}).".format(
                            sorted(required_keys - set(opt_flame_params.files))
                        )
                    )

            if stage is not None:
                self.stage = stage
                self.stage_step = stage_step


            if "crypto" in self.config["training.stages"]:
                if loaded_from_local_resume:
                    print("[JointTrainer] Resume Crypto Stage from local checkpoint (keep step/epoch).")
                    self.stage = "crypto"
                else:
                    print("[JointTrainer] Start Crypto Stage: Resetting Epoch/Step and Forcing Stage to 'crypto'.")
                    self.stage = "crypto"
                    self.current_epoch = 1
                    self.global_step = 0
                    self.stage_step = 0

        self.logger = logger
        self.tb_writer = config.get("tb_writer", None)
        self._crypto_micro_unfrozen = False
        self._crypto_micro_base_lrs = {}

        self._init_data()
        self._init_losses()
        self._set_stage(self.stage)

        torch.backends.cudnn.enabled = False


        self.all_lambdas = {}
        self.buffer = {}

        self._anon_boost_ema = None
        self._ac_rebound_best = None
        self._pair_route_ac_best = None
        self._pair_difficulty_ema = None
        self._artifact_pressure_ema = None
        prelen = len("training.lambda_")
        for k, v in self.config.items():
            if "lambda" not in k or "lambda_update_list" in k:
                continue
            self.all_lambdas[k[prelen:]] = v

    def _freeze(self, label):
        for group in self.optimizer.param_groups:
            if label in group["name"] or label == "all":
                group["params"][0].requires_grad = False

    def _unfreeze(self, label):
        for group in self.optimizer.param_groups:
            if label in group["name"] or label == "all":
                group["params"][0].requires_grad = True

    def _set_stage(self, stage):
        if stage != "crypto":
            raise ValueError(f"KeyAvatar supports only crypto stage, got {stage!r}.")

        self._crypto_micro_unfrozen = False
        self._freeze("all")
        self._unfreeze("crypto")
        freeze_shared_decoder = bool(self.config.get("crypto.freeze_shared_decoder_during_crypto", True))
        if (not freeze_shared_decoder) and (not self.config.get("crypto.freeze_head_mlp", False)):

            self._unfreeze("head_tex_mlp")
        train_shared_texture = bool(self.config.get("crypto.train_shared_texture_in_crypto", False))
        train_basic_texture = bool(self.config.get("crypto.train_head_tex_basic_in_crypto", train_shared_texture))
        train_view_texture = bool(self.config.get("crypto.train_head_tex_view_in_crypto", train_shared_texture))
        if (not freeze_shared_decoder) and train_basic_texture:
            self._unfreeze("head_tex_basic")
        if (not freeze_shared_decoder) and train_view_texture:
            self._unfreeze("head_tex_view")
        print(
            "[JointTrainer] Stage set to 'crypto': Training crypto modules"
            + (", plus explicit shared decoder/texture params." if not freeze_shared_decoder else " with shared renderer frozen.")
        )


        self.hairwrapper.update_use_flags(self.global_step)

    def _micro_unfreeze_group(self, label, lr_scale=1.0):
        lr_scale = float(lr_scale)
        for group in self.optimizer.param_groups:
            if label in group["name"]:
                group["params"][0].requires_grad = True
                key = group["name"]
                if key not in self._crypto_micro_base_lrs:
                    self._crypto_micro_base_lrs[key] = group.get("lr", self.lr)
                if lr_scale > 0:
                    group["lr"] = self._crypto_micro_base_lrs[key] * lr_scale

    def _update_crypto_micro_unfreeze(self):
        if self.stage != "crypto" or self._crypto_micro_unfrozen:
            return
        start = int(self.config.get("crypto.micro_unfreeze_start_step", -1))
        if start < 0 or self.global_step < start:
            return
        lr_scale = float(self.config.get("crypto.micro_unfreeze_lr_scale", 0.05))
        labels = []
        if bool(self.config.get("crypto.micro_unfreeze_head_tex_basic", False)):
            self._micro_unfreeze_group("head_tex_basic", lr_scale)
            labels.append("head_tex_basic")
        if bool(self.config.get("crypto.micro_unfreeze_head_tex_view", False)):
            self._micro_unfreeze_group("head_tex_view", lr_scale)
            labels.append("head_tex_view")
        if bool(self.config.get("crypto.micro_unfreeze_head_mlp", False)):
            self._micro_unfreeze_group("head_tex_mlp", lr_scale)
            labels.append("head_tex_mlp")
        if labels:
            self._crypto_micro_unfrozen = True
            if self.logger:
                self.logger.info(
                    "[CRYPTO_MICRO_UNFREEZE] step=%d labels=%s lr_scale=%.4f",
                    self.global_step,
                    ",".join(labels),
                    lr_scale,
                )

    def _resolve_resource_path(self, config_key, rel_path, legacy_path=None):
        candidates = []
        value = self.config.get(config_key, None)
        if value:
            candidates.append(str(value))

        data_root = os.environ.get("KEYAVATAR_DATA_ROOT", self.config.get("path.data_root", ""))
        project_root = self.config.get("path.project_root", os.path.dirname(os.path.abspath(__file__)))
        for root in (data_root, project_root):
            if root:
                candidates.append(os.path.join(str(root), rel_path))

        legacy_root = os.environ.get("KEYAVATAR_LEGACY_ROOT", "").strip()
        if legacy_root:
            candidates.append(os.path.join(legacy_root, rel_path))
        if legacy_path:
            candidates.append(legacy_path)
        for path in candidates:
            if path and os.path.exists(path):
                return path
        raise FileNotFoundError(
            f"Cannot find required resource for {config_key}. Tried: "
            + ", ".join([p for p in candidates if p])
        )

    def _init_nets(self, painting=False):
        if bool(self.config.get("pipe.use_hair", False)):
            raise ValueError("KeyAvatar mainline requires pipe.use_hair=false; MeGA hair rendering was removed.")
        self.hairwrapper = NullHairWrapper(self.config)
        self.facewrapper = MeshFaceWrapper(self.config, self.move_eyes, self.xyz_cond, painting=painting)


        key_dim = self.config.get("crypto.key_dim", 512)
        key_hidden = int(self.config.get("crypto.key_hidden_dim", 512))
        key_layers = int(self.config.get("crypto.key_num_layers", 3))
        key_act = self.config.get("crypto.key_activation", "silu")
        key_out_norm = bool(self.config.get("crypto.key_out_norm", True))
        key_learnable_scale = bool(self.config.get("crypto.key_learnable_out_scale", False))
        key_out_scale_init = float(self.config.get("crypto.key_out_scale_init", 1.0))
        key_use_tid = bool(self.config.get("crypto.key_use_target_embedding", False))
        key_num_tid = int(self.config.get("crypto.key_num_target_embeddings", 64))
        self.keynet = KeyNet(
            key_dim=key_dim,
            hidden_dim=key_hidden,
            num_layers=key_layers,
            activation=key_act,
            out_norm=key_out_norm,
            learnable_out_scale=key_learnable_scale,
            out_scale_init=key_out_scale_init,
            use_target_embedding=key_use_tid,
            num_target_embeddings=key_num_tid,
        ).cuda()

        self.keynet.register_buffer('fixed_z', torch.randn(1, key_dim).cuda())

        self.facewrapper.models["keynet"] = self.keynet
        self.region_identity_carrier = RegionIdentityCarrier().cuda()

        self.parameters_to_train = self.hairwrapper.get_optim_params() + self.facewrapper.get_optim_params()
        self.parameters_to_train += params_with_lr(
            list(self.keynet.named_parameters()), self.config["training.learning_rate"], label="crypto"
        )


        identity_backend = self.config.get("crypto.identity_train_backend", "facenet_vggface2")
        arcface_onnx_path = self.config.get("crypto.arcface_onnx_path", "")
        self.arcface = ArcFaceWrapper(
            device="cuda",
            backend=identity_backend,
            arcface_onnx_path=arcface_onnx_path,
        ).cuda()
        self.arcface.eval()
        for p in self.arcface.parameters():
            p.requires_grad_(False)


        self.lpips = None
        if self.config.get("crypto.w_lpips", 0.0) > 0:
            try:
                import lpips
                self.lpips = lpips.LPIPS(net="alex").cuda()
                self.lpips.eval()
                print("[JointTrainer] LPIPS enabled for crypto loss.")
            except Exception as e:
                print(f"[JointTrainer] Warning: LPIPS not available ({e}).")

    def _init_data(self):
        B, H, W = (
            self.config["data.per_gpu_batch_size"],
            self.config["data.img_h"],
            self.config["data.img_w"],
        )

        self.img = torch.zeros((B, H, W, 3), dtype=torch.float32).cuda()
        self.view = torch.zeros((B, 3, 8, 8), dtype=torch.float32).cuda()

        self.mask = {}
        self.mask["full"] = torch.zeros((B, H, W), dtype=torch.float32).cuda()
        self.mask["hair"] = torch.zeros((B, H, W), dtype=torch.float32).cuda()
        self.mask["head"] = torch.zeros((B, H, W), dtype=torch.float32).cuda()
        self.mask["erode_hair"] = torch.zeros((B, H, W), dtype=torch.float32).cuda()

        self.depth_map = torch.zeros((B, H, W), dtype=torch.float32).cuda()


        self.uv2verts_ids = np.load(
            self._resolve_resource_path(
                "face_data.unwrap_uv_idx_v_idx",
                "face-data/unwrap_uv_idx_v_idx.npy",
            )
        )
        self.uv2verts_bw = np.load(
            self._resolve_resource_path(
                "face_data.unwrap_uv_idx_bw",
                "face-data/unwrap_uv_idx_bw.npy",
            )
        )


        self.target_data = []
        self.target_face_data = []
        self.target_face_masks = []
        if self.config.get("crypto.targets"):
            import cv2
            print(f"[JointTrainer] Loading {len(self.config['crypto.targets'])} targets for One-Key-One-Target binding...")
            for t in self.config["crypto.targets"]:
                path = t["image_path"]
                if os.path.exists(path):

                    img = cv2.imread(path)
                    img = cv2.resize(img, (W, H))
                    img = img.astype(np.float32) / 255.0
                    img_tensor = torch.from_numpy(img).unsqueeze(0).float().cuda()
                    self.target_data.append(img_tensor)
                    if bool(self.config.get("crypto.teacher_face_only", False)):
                        face_img, face_mask = self._build_face_only_teacher_ref(
                            img_tensor, source_img=None, bg_mode="white"
                        )
                        self.target_face_data.append(face_img)
                        self.target_face_masks.append(face_mask)
                else:
                    print(f"[Warning] Target image not found: {path}")


        self.avoid_data = []
        if self.config.get("crypto.avoid_targets"):
            import cv2
            items = self.config["crypto.avoid_targets"]
            if isinstance(items, dict):
                items = [items]
            print(f"[JointTrainer] Loading {len(items)} avoid targets for identity repulsion...")
            for t in items:
                path = t["image_path"] if isinstance(t, dict) else str(t)
                if os.path.exists(path):
                    img = cv2.imread(path)
                    img = cv2.resize(img, (W, H))
                    img = img.astype(np.float32) / 255.0
                    img_tensor = torch.from_numpy(img).unsqueeze(0).float().cuda()
                    self.avoid_data.append(img_tensor)
                else:
                    print(f"[Warning] Avoid target image not found: {path}")


        self.mid_B_img = None
        self.mid_B_face_img = None
        self.mid_B_face_mask = None
        mid_path = self.config.get("crypto.mid_B_path", None)
        if mid_path and os.path.exists(mid_path):
            import cv2
            img = cv2.imread(mid_path)
            img = cv2.resize(img, (W, H))
            img = img.astype(np.float32) / 255.0
            self.mid_B_img = torch.from_numpy(img).unsqueeze(0).float().cuda()
            if bool(self.config.get("crypto.teacher_face_only", False)):
                self.mid_B_face_img, self.mid_B_face_mask = self._build_face_only_teacher_ref(
                    self.mid_B_img, source_img=None, bg_mode="white"
                )
        elif len(self.avoid_data) > 0:

            self.mid_B_img = self.avoid_data[0]
            if bool(self.config.get("crypto.teacher_face_only", False)):
                self.mid_B_face_img, self.mid_B_face_mask = self._build_face_only_teacher_ref(
                    self.mid_B_img, source_img=None, bg_mode="white"
                )


        self.teacher_targets = None
        self.teacher_map = {}
        self.teacher_map_name = {}
        self.teacher_img_shape = None
        teacher_dir = self.config.get("crypto.teacher_dir", None)
        if teacher_dir and os.path.isdir(teacher_dir):
            import re

            paths = []
            for fname in os.listdir(teacher_dir):
                if fname.lower().endswith(".png"):
                    paths.append(os.path.join(teacher_dir, fname))
            paths = sorted(paths)
            for p in paths:
                name = os.path.splitext(os.path.basename(p))[0]
                self.teacher_map_name[name] = p

                m_tail_fc = re.search(r"(\d+_\d+)$", name)
                if m_tail_fc:
                    self.teacher_map_name[m_tail_fc.group(1)] = p


                    try:
                        fidx = int(m_tail_fc.group(1).split("_")[0])
                        if fidx not in self.teacher_map:
                            self.teacher_map[fidx] = p
                    except Exception:
                        pass
                m_prefix = re.match(r"^(\d+)", name)
                if m_prefix:
                    fidx = int(m_prefix.group(1))
                    if fidx not in self.teacher_map:
                        self.teacher_map[fidx] = p

                if m_tail_fc is None:
                    m_suffix = re.search(r"(\d+)$", name)
                    if m_suffix:
                        fidx = int(m_suffix.group(1))
                        if fidx not in self.teacher_map:
                            self.teacher_map[fidx] = p
            if len(self.teacher_map) == 0 and len(self.teacher_map_name) == 0:
                print(f"[Warning] No valid teacher frames found in: {teacher_dir}")
            else:
                total = max(len(self.teacher_map), len(self.teacher_map_name))
                print(f"[JointTrainer] Loaded teacher sequence from {teacher_dir} with {total} frames.")
        elif teacher_dir:
            print(f"[Warning] Teacher dir not found: {teacher_dir}")

        self.target_flame_shape = None
        target_flame_path = self.config.get("crypto.target_flame_params_path", None)
        if not target_flame_path:
            target_ckpt_path = self.config.get("crypto.target_ckpt_path", None)
            if target_ckpt_path:
                target_flame_path = os.path.join(os.path.dirname(target_ckpt_path), "flame_params.npz")
        if target_flame_path:
            if os.path.exists(target_flame_path):
                try:
                    target_npz = np.load(target_flame_path)
                    if "shape" in target_npz.files:
                        target_shape = torch.from_numpy(target_npz["shape"]).float().cuda()
                        if target_shape.dim() == 1:
                            target_shape = target_shape.unsqueeze(0)
                        self.target_flame_shape = target_shape.detach()
                        print(f"[JointTrainer] Loaded target FLAME shape from {target_flame_path}.")
                    else:
                        print(f"[Warning] target FLAME params has no shape: {target_flame_path}")
                except Exception as exc:
                    print(f"[Warning] Failed to load target FLAME shape from {target_flame_path}: {exc}")
            else:
                print(f"[Warning] target FLAME params not found: {target_flame_path}")

    def _init_losses(self):


        self.train_losses = {
            "loss": AverageMeter("train_loss"),
            "metrics/ssim": AverageMeter("metrics.ssim"),
            "loss_pho/rgb.obj": AverageMeter("train_rgb_obj_loss"),
            "loss_pho/rgb.hair": AverageMeter("train_rgb_hair_loss"),
            "loss_pho/rgb.head": AverageMeter("train_rgb_head_loss"),
            "loss_pho/rgb.basic_head": AverageMeter("train_rgb_basic_head_loss"),
            "metric/arc_sim_A_C": AverageMeter("metric.arc_sim_A_C"),
            "metric/arc_sim_A_Ahat": AverageMeter("metric.arc_sim_A_Ahat"),
            "metric/arc_sim_A_Ahat_raw": AverageMeter("metric.arc_sim_A_Ahat_raw"),
            "metric/arc_sim_A_Ahat_samecrop": AverageMeter("metric.arc_sim_A_Ahat_samecrop"),
            "metric/arc_sim_A_Ahat_nomask": AverageMeter("metric.arc_sim_A_Ahat_nomask"),
            "metric/arc_sim_A_Ahat_crop_gap": AverageMeter("metric.arc_sim_A_Ahat_crop_gap"),
            "metric/arc_sim_A_wrong": AverageMeter("metric.arc_sim_A_wrong"),
            "metric/arc_sim_C_target": AverageMeter("metric.arc_sim_C_target"),
            "metric/arc_sim_C_avoid": AverageMeter("metric.arc_sim_C_avoid"),
            "metric/arc_sim_C_teacher": AverageMeter("metric.arc_sim_C_teacher"),
            "metric/arc_sim_wrong_Ahat": AverageMeter("metric.arc_sim_wrong_Ahat"),
            "metric/arc_sim_C_mid": AverageMeter("metric.arc_sim_C_mid"),
            "metric/arc_sim_C_B": AverageMeter("metric.arc_sim_C_B"),
            "metric/arc_sim_C_wrong": AverageMeter("metric.arc_sim_C_wrong"),
            "metric/arc_sim_C_Ahat": AverageMeter("metric.arc_sim_C_Ahat"),
            "loss_crypto/lpips": AverageMeter("loss_crypto_lpips"),
            "loss_crypto/style": AverageMeter("loss_crypto_style"),
            "loss_crypto/feature_pixel": AverageMeter("loss_crypto_feature_pixel"),
            "loss_crypto/feature_lpips": AverageMeter("loss_crypto_feature_lpips"),
            "loss_crypto/region_carrier": AverageMeter("loss_crypto_region_carrier"),
            "loss_crypto/region_luma_stat": AverageMeter("loss_crypto_region_luma_stat"),
            "loss_crypto/region_grad_stat": AverageMeter("loss_crypto_region_grad_stat"),
            "loss_crypto/region_lowfreq": AverageMeter("loss_crypto_region_lowfreq"),
            "loss_crypto/region_source_floor": AverageMeter("loss_crypto_region_source_floor"),
            "loss_crypto/eye_luma": AverageMeter("loss_crypto_eye_luma"),
            "loss_crypto/eye_spec": AverageMeter("loss_crypto_eye_spec"),
            "loss_crypto/eye_smooth": AverageMeter("loss_crypto_eye_smooth"),
            "loss_crypto/oral_luma": AverageMeter("loss_crypto_oral_luma"),
            "loss_crypto/oral_spec": AverageMeter("loss_crypto_oral_spec"),
            "loss_crypto/oral_smooth": AverageMeter("loss_crypto_oral_smooth"),
            "loss_crypto/oral_darkshift": AverageMeter("loss_crypto_oral_darkshift"),
            "loss_crypto/id_balance": AverageMeter("loss_crypto_id_balance"),
            "loss_crypto/skin_tone": AverageMeter("loss_crypto_skin_tone"),
            "loss_crypto/chroma_anchor": AverageMeter("loss_crypto_chroma_anchor"),
            "loss_crypto/dec_chroma_anchor": AverageMeter("loss_crypto_dec_chroma_anchor"),
            "loss_crypto/wrong_chroma_anchor": AverageMeter("loss_crypto_wrong_chroma_anchor"),
            "loss_crypto/red_balance": AverageMeter("loss_crypto_red_balance"),
            "loss_crypto/highlight": AverageMeter("loss_crypto_highlight"),
            "loss_crypto/dec_highlight": AverageMeter("loss_crypto_dec_highlight"),
            "loss_crypto/wrong_highlight": AverageMeter("loss_crypto_wrong_highlight"),
            "loss_crypto/teacher_avoid": AverageMeter("loss_crypto_teacher_avoid"),
            "loss_crypto/tv": AverageMeter("loss_crypto_tv"),
            "loss_crypto/boundary": AverageMeter("loss_crypto_boundary"),
            "loss_crypto/nonface_consistency": AverageMeter("loss_crypto_nonface_consistency"),
            "loss_crypto/enc_range": AverageMeter("loss_crypto_enc_range"),
            "loss_crypto/mid_id": AverageMeter("loss_crypto_mid_id"),
            "loss_crypto/wrong_id": AverageMeter("loss_crypto_wrong_id"),
            "loss_crypto/wrong_sim": AverageMeter("loss_crypto_wrong_sim"),
            "loss_crypto/wrong_anchor": AverageMeter("loss_crypto_wrong_anchor"),
            "loss_crypto/wrong_sep": AverageMeter("loss_crypto_wrong_sep"),
            "loss_crypto/wrong_feature_sep": AverageMeter("loss_crypto_wrong_feature_sep"),
            "loss_crypto/wrong_c_id": AverageMeter("loss_crypto_wrong_c_id"),
            "loss_crypto/wrong_to_c": AverageMeter("loss_crypto_wrong_to_c"),
            "loss_crypto/wrong_natural": AverageMeter("loss_crypto_wrong_natural"),
            "loss_crypto/spot": AverageMeter("loss_crypto_spot"),
            "loss_crypto/color_outlier": AverageMeter("loss_crypto_color_outlier"),
            "loss_crypto/patch_artifact": AverageMeter("loss_crypto_patch_artifact"),
            "loss_crypto/struct_artifact": AverageMeter("loss_crypto_struct_artifact"),
            "loss_crypto/id_clean_guard": AverageMeter("loss_crypto_id_clean_guard"),
            "loss_crypto/anon_hard": AverageMeter("loss_crypto_anon_hard"),
            "loss_crypto/anon_floor": AverageMeter("loss_crypto_anon_floor"),
            "loss_crypto/ac_rebound": AverageMeter("loss_crypto_ac_rebound"),
            "loss_crypto/cap_src": AverageMeter("loss_crypto_cap_src"),
            "loss_crypto/cap_B": AverageMeter("loss_crypto_cap_B"),
            "loss_crypto/grad": AverageMeter("loss_crypto_grad"),
            "loss_crypto/dec_ssim": AverageMeter("loss_crypto_dec_ssim"),
            "loss_crypto/dec_lpips": AverageMeter("loss_crypto_dec_lpips"),
            "loss_crypto/dec_floor": AverageMeter("loss_crypto_dec_floor"),
            "loss_crypto/dec_core": AverageMeter("loss_crypto_dec_core"),
            "loss_crypto/dec_boundary": AverageMeter("loss_crypto_dec_boundary"),
            "loss_crypto/dec_range": AverageMeter("loss_crypto_dec_range"),
            "loss_crypto/dec_from_enc": AverageMeter("loss_crypto_dec_from_enc"),
            "loss_crypto/dec_from_enc_id": AverageMeter("loss_crypto_dec_from_enc_id"),
            "loss_crypto/latent_cycle": AverageMeter("loss_crypto_latent_cycle"),
            "loss_crypto/region_identity_budget": AverageMeter("loss_crypto_region_identity_budget"),
            "loss_crypto/identity_direction": AverageMeter("loss_crypto_identity_direction"),
            "loss_crypto/visible_direction": AverageMeter("loss_crypto_visible_direction"),
            "loss_crypto/s3_dec_inv_res": AverageMeter("loss_crypto_s3_dec_inv_res"),
            "loss_crypto/s3_dec_inv_grad": AverageMeter("loss_crypto_s3_dec_inv_grad"),
            "loss_crypto/s3_dec_inv_ring": AverageMeter("loss_crypto_s3_dec_inv_ring"),
            "loss_crypto/geo_enc": AverageMeter("loss_crypto_geo_enc"),
            "loss_crypto/geo_dec": AverageMeter("loss_crypto_geo_dec"),
            "loss_crypto/geo_wrong": AverageMeter("loss_crypto_geo_wrong"),
            "loss_crypto/feature_structure_target": AverageMeter("loss_crypto_feature_structure_target"),
            "loss_crypto/feature_structure_move": AverageMeter("loss_crypto_feature_structure_move"),
            "loss_crypto/feature_structure_outline": AverageMeter("loss_crypto_feature_structure_outline"),
            "loss_crypto/flame_delta_structure": AverageMeter("loss_crypto_flame_delta_structure"),
            "loss_crypto/src_l1_away": AverageMeter("loss_crypto_src_l1_away"),
            "loss_crypto/key_margin": AverageMeter("loss_crypto_key_margin"),
            "loss_crypto/key_orth": AverageMeter("loss_crypto_key_orth"),
            "loss_crypto/key_entropy": AverageMeter("loss_crypto_key_entropy"),
            "metric/key_l2": AverageMeter("metric.key_l2"),
            "metric/key_cos": AverageMeter("metric.key_cos"),
            "metric/key_entropy": AverageMeter("metric.key_entropy"),
            "metric/anon_boost": AverageMeter("metric.anon_boost"),
            "metric/anon_raw": AverageMeter("metric.anon_raw"),
            "metric/anon_interval_gate": AverageMeter("metric.anon_interval_gate"),
            "metric/anon_floor_gate": AverageMeter("metric.anon_floor_gate"),
            "metric/anon_overshoot_pressure": AverageMeter("metric.anon_overshoot_pressure"),
            "metric/anon_overshoot_gate": AverageMeter("metric.anon_overshoot_gate"),
            "metric/key_guard": AverageMeter("metric.key_guard"),
            "metric/quality_guard": AverageMeter("metric.quality_guard"),
            "metric/recon_boost": AverageMeter("metric.recon_boost"),
            "metric/decode_safety": AverageMeter("metric.decode_safety"),
            "metric/decode_safety_gate": AverageMeter("metric.decode_safety_gate"),
            "metric/decode_safety_recon": AverageMeter("metric.decode_safety_recon"),
            "metric/natural_guard": AverageMeter("metric.natural_guard"),
            "metric/natural_recon_boost": AverageMeter("metric.natural_recon_boost"),
            "metric/wrong_guard": AverageMeter("metric.wrong_guard"),
            "metric/wrong_natural_boost": AverageMeter("metric.wrong_natural_boost"),
            "metric/wrong_emergency_phase": AverageMeter("metric.wrong_emergency_phase"),
            "metric/wrong_to_c_phase": AverageMeter("metric.wrong_to_c_phase"),
            "metric/wrong_to_c_safe_gate": AverageMeter("metric.wrong_to_c_safe_gate"),
            "metric/ac_rebound": AverageMeter("metric.ac_rebound"),
            "metric/ac_best": AverageMeter("metric.ac_best"),
            "metric/ac_rebound_phase": AverageMeter("metric.ac_rebound_phase"),
            "metric/ac_rebound_bridge": AverageMeter("metric.ac_rebound_bridge"),
            "metric/geo_shift_enc": AverageMeter("metric.geo_shift_enc"),
            "metric/geo_shift_wrong": AverageMeter("metric.geo_shift_wrong"),
            "metric/flame_warp_shift": AverageMeter("metric.flame_warp_shift"),
            "metric/feature_structure_gate": AverageMeter("metric.feature_structure_gate"),
            "metric/feature_structure_ca": AverageMeter("metric.feature_structure_ca"),
            "metric/feature_structure_cb": AverageMeter("metric.feature_structure_cb"),
            "metric/feature_structure_outline": AverageMeter("metric.feature_structure_outline"),
            "metric/flame_delta_gate": AverageMeter("metric.flame_delta_gate"),
            "metric/flame_delta_ca": AverageMeter("metric.flame_delta_ca"),
            "metric/flame_delta_cb": AverageMeter("metric.flame_delta_cb"),
            "metric/flame_delta_ratio": AverageMeter("metric.flame_delta_ratio"),
            "metric/flame_delta_cos": AverageMeter("metric.flame_delta_cos"),
            "metric/src_l1_C_A": AverageMeter("metric.src_l1_C_A"),
            "metric/nonface_l1": AverageMeter("metric.nonface_l1"),
            "metric/wrong_sep_l1": AverageMeter("metric.wrong_sep_l1"),
            "metric/wrong_feature_l1": AverageMeter("metric.wrong_feature_l1"),
            "metric/skin_luma_gap": AverageMeter("metric.skin_luma_gap"),
            "metric/skin_chroma_gap": AverageMeter("metric.skin_chroma_gap"),
            "metric/skin_coverage": AverageMeter("metric.skin_coverage"),
            "metric/chroma_gap": AverageMeter("metric.chroma_gap"),
            "metric/chroma_luma_gap": AverageMeter("metric.chroma_luma_gap"),
            "metric/dec_chroma_gap": AverageMeter("metric.dec_chroma_gap"),
            "metric/wrong_chroma_gap": AverageMeter("metric.wrong_chroma_gap"),
            "metric/color_outlier_gap": AverageMeter("metric.color_outlier_gap"),
            "metric/patch_luma_gap": AverageMeter("metric.patch_luma_gap"),
            "metric/patch_grad_gap": AverageMeter("metric.patch_grad_gap"),
            "metric/struct_luma_gap": AverageMeter("metric.struct_luma_gap"),
            "metric/struct_grad_gap": AverageMeter("metric.struct_grad_gap"),
            "metric/struct_edge_gap": AverageMeter("metric.struct_edge_gap"),
            "metric/id_clean_luma_gap": AverageMeter("metric.id_clean_luma_gap"),
            "metric/id_clean_struct_gap": AverageMeter("metric.id_clean_struct_gap"),
            "metric/id_clean_color_gap": AverageMeter("metric.id_clean_color_gap"),
            "metric/id_artifact_pressure": AverageMeter("metric.id_artifact_pressure"),
            "metric/wrong_to_c_l1": AverageMeter("metric.wrong_to_c_l1"),
            "metric/red_rg_gap": AverageMeter("metric.red_rg_gap"),
            "metric/red_rb_gap": AverageMeter("metric.red_rb_gap"),
            "metric/highlight_peak": AverageMeter("metric.highlight_peak"),
            "metric/highlight_coverage": AverageMeter("metric.highlight_coverage"),
            "metric/dec_highlight_peak": AverageMeter("metric.dec_highlight_peak"),
            "metric/dec_highlight_coverage": AverageMeter("metric.dec_highlight_coverage"),
            "metric/wrong_highlight_peak": AverageMeter("metric.wrong_highlight_peak"),
            "metric/wrong_highlight_coverage": AverageMeter("metric.wrong_highlight_coverage"),
            "metric/eye_luma_gap": AverageMeter("metric.eye_luma_gap"),
            "metric/eye_spec_peak": AverageMeter("metric.eye_spec_peak"),
            "metric/eye_dark_gap": AverageMeter("metric.eye_dark_gap"),
            "metric/eye_blue_gap": AverageMeter("metric.eye_blue_gap"),
            "metric/eye_shortcut_pressure": AverageMeter("metric.eye_shortcut_pressure"),
            "metric/eye_shortcut_gate": AverageMeter("metric.eye_shortcut_gate"),
            "metric/eye_cov": AverageMeter("metric.eye_cov"),
            "metric/oral_luma_gap": AverageMeter("metric.oral_luma_gap"),
            "metric/oral_spec_peak": AverageMeter("metric.oral_spec_peak"),
            "metric/oral_artifact_pressure": AverageMeter("metric.oral_artifact_pressure"),
            "metric/oral_cov": AverageMeter("metric.oral_cov"),
            "metric/s3_phase": AverageMeter("metric.s3_phase"),
            "metric/s4_phase": AverageMeter("metric.s4_phase"),
            "metric/feature_cov": AverageMeter("metric.feature_cov"),
            "metric/region_carrier_gate": AverageMeter("metric.region_carrier_gate"),
            "metric/region_change": AverageMeter("metric.region_change"),
            "metric/region_lowfreq_change": AverageMeter("metric.region_lowfreq_change"),
            "metric/region_teacher_gap": AverageMeter("metric.region_teacher_gap"),
            "metric/region_cov": AverageMeter("metric.region_cov"),
            "metric/identity_carrier_l1": AverageMeter("metric.identity_carrier_l1"),
            "metric/identity_carrier_rms": AverageMeter("metric.identity_carrier_rms"),
            "metric/identity_carrier_max": AverageMeter("metric.identity_carrier_max"),
            "metric/region_identity_l1": AverageMeter("metric.region_identity_l1"),
            "metric/region_identity_rms": AverageMeter("metric.region_identity_rms"),
            "metric/region_identity_max": AverageMeter("metric.region_identity_max"),
            "metric/region_identity_tv": AverageMeter("metric.region_identity_tv"),
            "metric/region_identity_spike": AverageMeter("metric.region_identity_spike"),
            "metric/latent_cycle_l1": AverageMeter("metric.latent_cycle_l1"),
            "metric/latent_cycle_rms": AverageMeter("metric.latent_cycle_rms"),
            "metric/latent_cycle_max": AverageMeter("metric.latent_cycle_max"),
            "metric/latent_encrypt_delta_l1": AverageMeter("metric.latent_encrypt_delta_l1"),
            "metric/arc_sim_A_B": AverageMeter("metric.arc_sim_A_B"),
            "metric/arc_sim_A_target": AverageMeter("metric.arc_sim_A_target"),
            "metric/identity_direction_cos": AverageMeter("metric.identity_direction_cos"),
            "metric/visible_direction_cos": AverageMeter("metric.visible_direction_cos"),
            "metric/visible_direction_mag": AverageMeter("metric.visible_direction_mag"),
            "metric/identity_shortcut_gate": AverageMeter("metric.identity_shortcut_gate"),
            "metric/identity_stall_gate": AverageMeter("metric.identity_stall_gate"),
            "metric/pair_route_gate": AverageMeter("metric.pair_route_gate"),
            "metric/pair_route_structure_need": AverageMeter("metric.pair_route_structure_need"),
            "metric/pair_route_regress_gate": AverageMeter("metric.pair_route_regress_gate"),
            "metric/pair_route_clean_gate": AverageMeter("metric.pair_route_clean_gate"),
            "metric/pair_route_carrier_gate": AverageMeter("metric.pair_route_carrier_gate"),
            "metric/region_decode_gate": AverageMeter("metric.region_decode_gate"),
            "metric/pair_difficulty": AverageMeter("metric.pair_difficulty"),
            "metric/pair_teacher_boost": AverageMeter("metric.pair_teacher_boost"),
            "metric/pair_natural_boost": AverageMeter("metric.pair_natural_boost"),
            "metric/pair_anon_damp": AverageMeter("metric.pair_anon_damp"),
            "metric/artifact_pressure": AverageMeter("metric.artifact_pressure"),
            "metric/artifact_natural_boost": AverageMeter("metric.artifact_natural_boost"),
            "metric/artifact_teacher_damp": AverageMeter("metric.artifact_teacher_damp"),
            "metric/artifact_anon_damp": AverageMeter("metric.artifact_anon_damp"),
            "metric/artifact_wrong_damp": AverageMeter("metric.artifact_wrong_damp"),
            "loss_geo/silh.hair": AverageMeter("train_silh_hair_loss"),
            "loss_geo/depth.head": AverageMeter("train_depth_head_loss"),
            "loss_geo/normal.head": AverageMeter("train_normal_head_loss"),
            "loss_pho/ssim.obj": AverageMeter("train_ssim_obj_loss"),
            "loss_pho/ssim.hair": AverageMeter("train_ssim_hair_loss"),
            "loss_pho/ssim.head": AverageMeter("train_ssim_head_loss"),
            "loss_reg/mesh.laplacian": AverageMeter("train_mesh_laplacian_loss"),
            "loss_reg/mesh.normal": AverageMeter("train_mesh_normal_loss"),
            "loss_reg/mesh.edges": AverageMeter("train_mesh_edges_loss"),
            "loss_reg/mesh.vscale": AverageMeter("train_mesh_vscale_loss"),
            "loss_reg/silh.solid_hair": AverageMeter("train_silh_solid_hair_loss"),
            "metric/teacher_hit_rate": AverageMeter("metric.teacher_hit_rate"),
            "metric/teacher_fallback_rate": AverageMeter("metric.teacher_fallback_rate"),
            "metric/teacher_missing_rate": AverageMeter("metric.teacher_missing_rate"),
        }
        self.val_losses = {
            "loss": AverageMeter("val_loss"),
            "metrics/mse": AverageMeter("metrics.mse"),
            "metrics/psnr": AverageMeter("metrics.psnr"),
            "metrics/ssim": AverageMeter("metrics.ssim"),
            "loss_pho/rgb.obj": AverageMeter("val_rgb_obj_loss"),
            "loss_pho/rgb.hair": AverageMeter("val_rgb_hair_loss"),
            "loss_pho/rgb.head": AverageMeter("val_rgb_head_loss"),
            "loss_pho/rgb.basic_head": AverageMeter("val_rgb_basic_head_loss"),
            "metric/arc_sim_A_C": AverageMeter("metric.arc_sim_A_C"),
            "metric/arc_sim_A_Ahat": AverageMeter("metric.arc_sim_A_Ahat"),
            "metric/arc_sim_A_Ahat_raw": AverageMeter("metric.arc_sim_A_Ahat_raw"),
            "metric/arc_sim_A_Ahat_samecrop": AverageMeter("metric.arc_sim_A_Ahat_samecrop"),
            "metric/arc_sim_A_Ahat_nomask": AverageMeter("metric.arc_sim_A_Ahat_nomask"),
            "metric/arc_sim_A_Ahat_crop_gap": AverageMeter("metric.arc_sim_A_Ahat_crop_gap"),
            "metric/arc_sim_A_wrong": AverageMeter("metric.arc_sim_A_wrong"),
            "metric/arc_sim_C_target": AverageMeter("metric.arc_sim_C_target"),
            "metric/arc_sim_C_avoid": AverageMeter("metric.arc_sim_C_avoid"),
            "metric/arc_sim_C_teacher": AverageMeter("metric.arc_sim_C_teacher"),
            "metric/arc_sim_wrong_Ahat": AverageMeter("metric.arc_sim_wrong_Ahat"),
            "metric/arc_sim_C_mid": AverageMeter("metric.arc_sim_C_mid"),
            "metric/arc_sim_C_B": AverageMeter("metric.arc_sim_C_B"),
            "metric/arc_sim_C_wrong": AverageMeter("metric.arc_sim_C_wrong"),
            "metric/arc_sim_C_Ahat": AverageMeter("metric.arc_sim_C_Ahat"),
            "loss_crypto/lpips": AverageMeter("loss_crypto_lpips"),
            "loss_crypto/style": AverageMeter("loss_crypto_style"),
            "loss_crypto/feature_pixel": AverageMeter("loss_crypto_feature_pixel"),
            "loss_crypto/feature_lpips": AverageMeter("loss_crypto_feature_lpips"),
            "loss_crypto/region_carrier": AverageMeter("loss_crypto_region_carrier"),
            "loss_crypto/region_luma_stat": AverageMeter("loss_crypto_region_luma_stat"),
            "loss_crypto/region_grad_stat": AverageMeter("loss_crypto_region_grad_stat"),
            "loss_crypto/region_lowfreq": AverageMeter("loss_crypto_region_lowfreq"),
            "loss_crypto/region_source_floor": AverageMeter("loss_crypto_region_source_floor"),
            "loss_crypto/eye_luma": AverageMeter("loss_crypto_eye_luma"),
            "loss_crypto/eye_spec": AverageMeter("loss_crypto_eye_spec"),
            "loss_crypto/eye_smooth": AverageMeter("loss_crypto_eye_smooth"),
            "loss_crypto/oral_luma": AverageMeter("loss_crypto_oral_luma"),
            "loss_crypto/oral_spec": AverageMeter("loss_crypto_oral_spec"),
            "loss_crypto/oral_smooth": AverageMeter("loss_crypto_oral_smooth"),
            "loss_crypto/oral_darkshift": AverageMeter("loss_crypto_oral_darkshift"),
            "loss_crypto/id_balance": AverageMeter("loss_crypto_id_balance"),
            "loss_crypto/skin_tone": AverageMeter("loss_crypto_skin_tone"),
            "loss_crypto/chroma_anchor": AverageMeter("loss_crypto_chroma_anchor"),
            "loss_crypto/dec_chroma_anchor": AverageMeter("loss_crypto_dec_chroma_anchor"),
            "loss_crypto/wrong_chroma_anchor": AverageMeter("loss_crypto_wrong_chroma_anchor"),
            "loss_crypto/red_balance": AverageMeter("loss_crypto_red_balance"),
            "loss_crypto/highlight": AverageMeter("loss_crypto_highlight"),
            "loss_crypto/dec_highlight": AverageMeter("loss_crypto_dec_highlight"),
            "loss_crypto/wrong_highlight": AverageMeter("loss_crypto_wrong_highlight"),
            "loss_crypto/teacher_avoid": AverageMeter("loss_crypto_teacher_avoid"),
            "loss_crypto/tv": AverageMeter("loss_crypto_tv"),
            "loss_crypto/boundary": AverageMeter("loss_crypto_boundary"),
            "loss_crypto/nonface_consistency": AverageMeter("loss_crypto_nonface_consistency"),
            "loss_crypto/enc_range": AverageMeter("loss_crypto_enc_range"),
            "loss_crypto/mid_id": AverageMeter("loss_crypto_mid_id"),
            "loss_crypto/wrong_id": AverageMeter("loss_crypto_wrong_id"),
            "loss_crypto/wrong_sim": AverageMeter("loss_crypto_wrong_sim"),
            "loss_crypto/wrong_anchor": AverageMeter("loss_crypto_wrong_anchor"),
            "loss_crypto/wrong_sep": AverageMeter("loss_crypto_wrong_sep"),
            "loss_crypto/wrong_feature_sep": AverageMeter("loss_crypto_wrong_feature_sep"),
            "loss_crypto/wrong_c_id": AverageMeter("loss_crypto_wrong_c_id"),
            "loss_crypto/wrong_to_c": AverageMeter("loss_crypto_wrong_to_c"),
            "loss_crypto/wrong_natural": AverageMeter("loss_crypto_wrong_natural"),
            "loss_crypto/spot": AverageMeter("loss_crypto_spot"),
            "loss_crypto/color_outlier": AverageMeter("loss_crypto_color_outlier"),
            "loss_crypto/patch_artifact": AverageMeter("loss_crypto_patch_artifact"),
            "loss_crypto/struct_artifact": AverageMeter("loss_crypto_struct_artifact"),
            "loss_crypto/id_clean_guard": AverageMeter("loss_crypto_id_clean_guard"),
            "loss_crypto/anon_hard": AverageMeter("loss_crypto_anon_hard"),
            "loss_crypto/anon_floor": AverageMeter("loss_crypto_anon_floor"),
            "loss_crypto/ac_rebound": AverageMeter("loss_crypto_ac_rebound"),
            "loss_crypto/cap_src": AverageMeter("loss_crypto_cap_src"),
            "loss_crypto/cap_B": AverageMeter("loss_crypto_cap_B"),
            "loss_crypto/grad": AverageMeter("loss_crypto_grad"),
            "loss_crypto/dec_ssim": AverageMeter("loss_crypto_dec_ssim"),
            "loss_crypto/dec_lpips": AverageMeter("loss_crypto_dec_lpips"),
            "loss_crypto/dec_floor": AverageMeter("loss_crypto_dec_floor"),
            "loss_crypto/dec_core": AverageMeter("loss_crypto_dec_core"),
            "loss_crypto/dec_boundary": AverageMeter("loss_crypto_dec_boundary"),
            "loss_crypto/dec_range": AverageMeter("loss_crypto_dec_range"),
            "loss_crypto/dec_from_enc": AverageMeter("loss_crypto_dec_from_enc"),
            "loss_crypto/dec_from_enc_id": AverageMeter("loss_crypto_dec_from_enc_id"),
            "loss_crypto/latent_cycle": AverageMeter("loss_crypto_latent_cycle"),
            "loss_crypto/region_identity_budget": AverageMeter("loss_crypto_region_identity_budget"),
            "loss_crypto/identity_direction": AverageMeter("loss_crypto_identity_direction"),
            "loss_crypto/visible_direction": AverageMeter("loss_crypto_visible_direction"),
            "loss_crypto/s3_dec_inv_res": AverageMeter("loss_crypto_s3_dec_inv_res"),
            "loss_crypto/s3_dec_inv_grad": AverageMeter("loss_crypto_s3_dec_inv_grad"),
            "loss_crypto/s3_dec_inv_ring": AverageMeter("loss_crypto_s3_dec_inv_ring"),
            "loss_crypto/geo_enc": AverageMeter("loss_crypto_geo_enc"),
            "loss_crypto/geo_dec": AverageMeter("loss_crypto_geo_dec"),
            "loss_crypto/geo_wrong": AverageMeter("loss_crypto_geo_wrong"),
            "loss_crypto/feature_structure_target": AverageMeter("loss_crypto_feature_structure_target"),
            "loss_crypto/feature_structure_move": AverageMeter("loss_crypto_feature_structure_move"),
            "loss_crypto/feature_structure_outline": AverageMeter("loss_crypto_feature_structure_outline"),
            "loss_crypto/flame_delta_structure": AverageMeter("loss_crypto_flame_delta_structure"),
            "loss_crypto/src_l1_away": AverageMeter("loss_crypto_src_l1_away"),
            "loss_crypto/key_margin": AverageMeter("loss_crypto_key_margin"),
            "loss_crypto/key_orth": AverageMeter("loss_crypto_key_orth"),
            "loss_crypto/key_entropy": AverageMeter("loss_crypto_key_entropy"),
            "metric/key_l2": AverageMeter("metric.key_l2"),
            "metric/key_cos": AverageMeter("metric.key_cos"),
            "metric/key_entropy": AverageMeter("metric.key_entropy"),
            "metric/anon_boost": AverageMeter("metric.anon_boost"),
            "metric/anon_raw": AverageMeter("metric.anon_raw"),
            "metric/anon_interval_gate": AverageMeter("metric.anon_interval_gate"),
            "metric/anon_floor_gate": AverageMeter("metric.anon_floor_gate"),
            "metric/anon_overshoot_pressure": AverageMeter("metric.anon_overshoot_pressure"),
            "metric/anon_overshoot_gate": AverageMeter("metric.anon_overshoot_gate"),
            "metric/key_guard": AverageMeter("metric.key_guard"),
            "metric/quality_guard": AverageMeter("metric.quality_guard"),
            "metric/recon_boost": AverageMeter("metric.recon_boost"),
            "metric/decode_safety": AverageMeter("metric.decode_safety"),
            "metric/decode_safety_gate": AverageMeter("metric.decode_safety_gate"),
            "metric/decode_safety_recon": AverageMeter("metric.decode_safety_recon"),
            "metric/natural_guard": AverageMeter("metric.natural_guard"),
            "metric/natural_recon_boost": AverageMeter("metric.natural_recon_boost"),
            "metric/wrong_guard": AverageMeter("metric.wrong_guard"),
            "metric/wrong_natural_boost": AverageMeter("metric.wrong_natural_boost"),
            "metric/wrong_emergency_phase": AverageMeter("metric.wrong_emergency_phase"),
            "metric/wrong_to_c_phase": AverageMeter("metric.wrong_to_c_phase"),
            "metric/wrong_to_c_safe_gate": AverageMeter("metric.wrong_to_c_safe_gate"),
            "metric/ac_rebound": AverageMeter("metric.ac_rebound"),
            "metric/ac_best": AverageMeter("metric.ac_best"),
            "metric/ac_rebound_phase": AverageMeter("metric.ac_rebound_phase"),
            "metric/ac_rebound_bridge": AverageMeter("metric.ac_rebound_bridge"),
            "metric/geo_shift_enc": AverageMeter("metric.geo_shift_enc"),
            "metric/geo_shift_wrong": AverageMeter("metric.geo_shift_wrong"),
            "metric/flame_warp_shift": AverageMeter("metric.flame_warp_shift"),
            "metric/feature_structure_gate": AverageMeter("metric.feature_structure_gate"),
            "metric/feature_structure_ca": AverageMeter("metric.feature_structure_ca"),
            "metric/feature_structure_cb": AverageMeter("metric.feature_structure_cb"),
            "metric/feature_structure_outline": AverageMeter("metric.feature_structure_outline"),
            "metric/flame_delta_gate": AverageMeter("metric.flame_delta_gate"),
            "metric/flame_delta_ca": AverageMeter("metric.flame_delta_ca"),
            "metric/flame_delta_cb": AverageMeter("metric.flame_delta_cb"),
            "metric/flame_delta_ratio": AverageMeter("metric.flame_delta_ratio"),
            "metric/flame_delta_cos": AverageMeter("metric.flame_delta_cos"),
            "metric/src_l1_C_A": AverageMeter("metric.src_l1_C_A"),
            "metric/nonface_l1": AverageMeter("metric.nonface_l1"),
            "metric/wrong_sep_l1": AverageMeter("metric.wrong_sep_l1"),
            "metric/wrong_feature_l1": AverageMeter("metric.wrong_feature_l1"),
            "metric/skin_luma_gap": AverageMeter("metric.skin_luma_gap"),
            "metric/skin_chroma_gap": AverageMeter("metric.skin_chroma_gap"),
            "metric/skin_coverage": AverageMeter("metric.skin_coverage"),
            "metric/chroma_gap": AverageMeter("metric.chroma_gap"),
            "metric/chroma_luma_gap": AverageMeter("metric.chroma_luma_gap"),
            "metric/dec_chroma_gap": AverageMeter("metric.dec_chroma_gap"),
            "metric/wrong_chroma_gap": AverageMeter("metric.wrong_chroma_gap"),
            "metric/color_outlier_gap": AverageMeter("metric.color_outlier_gap"),
            "metric/patch_luma_gap": AverageMeter("metric.patch_luma_gap"),
            "metric/patch_grad_gap": AverageMeter("metric.patch_grad_gap"),
            "metric/struct_luma_gap": AverageMeter("metric.struct_luma_gap"),
            "metric/struct_grad_gap": AverageMeter("metric.struct_grad_gap"),
            "metric/struct_edge_gap": AverageMeter("metric.struct_edge_gap"),
            "metric/id_clean_luma_gap": AverageMeter("metric.id_clean_luma_gap"),
            "metric/id_clean_struct_gap": AverageMeter("metric.id_clean_struct_gap"),
            "metric/id_clean_color_gap": AverageMeter("metric.id_clean_color_gap"),
            "metric/id_artifact_pressure": AverageMeter("metric.id_artifact_pressure"),
            "metric/wrong_to_c_l1": AverageMeter("metric.wrong_to_c_l1"),
            "metric/red_rg_gap": AverageMeter("metric.red_rg_gap"),
            "metric/red_rb_gap": AverageMeter("metric.red_rb_gap"),
            "metric/highlight_peak": AverageMeter("metric.highlight_peak"),
            "metric/highlight_coverage": AverageMeter("metric.highlight_coverage"),
            "metric/dec_highlight_peak": AverageMeter("metric.dec_highlight_peak"),
            "metric/dec_highlight_coverage": AverageMeter("metric.dec_highlight_coverage"),
            "metric/wrong_highlight_peak": AverageMeter("metric.wrong_highlight_peak"),
            "metric/wrong_highlight_coverage": AverageMeter("metric.wrong_highlight_coverage"),
            "metric/eye_luma_gap": AverageMeter("metric.eye_luma_gap"),
            "metric/eye_spec_peak": AverageMeter("metric.eye_spec_peak"),
            "metric/eye_dark_gap": AverageMeter("metric.eye_dark_gap"),
            "metric/eye_blue_gap": AverageMeter("metric.eye_blue_gap"),
            "metric/eye_shortcut_pressure": AverageMeter("metric.eye_shortcut_pressure"),
            "metric/eye_shortcut_gate": AverageMeter("metric.eye_shortcut_gate"),
            "metric/eye_cov": AverageMeter("metric.eye_cov"),
            "metric/oral_luma_gap": AverageMeter("metric.oral_luma_gap"),
            "metric/oral_spec_peak": AverageMeter("metric.oral_spec_peak"),
            "metric/oral_artifact_pressure": AverageMeter("metric.oral_artifact_pressure"),
            "metric/oral_cov": AverageMeter("metric.oral_cov"),
            "metric/s3_phase": AverageMeter("metric.s3_phase"),
            "metric/s4_phase": AverageMeter("metric.s4_phase"),
            "metric/feature_cov": AverageMeter("metric.feature_cov"),
            "metric/region_carrier_gate": AverageMeter("metric.region_carrier_gate"),
            "metric/region_change": AverageMeter("metric.region_change"),
            "metric/region_lowfreq_change": AverageMeter("metric.region_lowfreq_change"),
            "metric/region_teacher_gap": AverageMeter("metric.region_teacher_gap"),
            "metric/region_cov": AverageMeter("metric.region_cov"),
            "metric/identity_carrier_l1": AverageMeter("metric.identity_carrier_l1"),
            "metric/identity_carrier_rms": AverageMeter("metric.identity_carrier_rms"),
            "metric/identity_carrier_max": AverageMeter("metric.identity_carrier_max"),
            "metric/region_identity_l1": AverageMeter("metric.region_identity_l1"),
            "metric/region_identity_rms": AverageMeter("metric.region_identity_rms"),
            "metric/region_identity_max": AverageMeter("metric.region_identity_max"),
            "metric/region_identity_tv": AverageMeter("metric.region_identity_tv"),
            "metric/region_identity_spike": AverageMeter("metric.region_identity_spike"),
            "metric/latent_cycle_l1": AverageMeter("metric.latent_cycle_l1"),
            "metric/latent_cycle_rms": AverageMeter("metric.latent_cycle_rms"),
            "metric/latent_cycle_max": AverageMeter("metric.latent_cycle_max"),
            "metric/latent_encrypt_delta_l1": AverageMeter("metric.latent_encrypt_delta_l1"),
            "metric/arc_sim_A_B": AverageMeter("metric.arc_sim_A_B"),
            "metric/arc_sim_A_target": AverageMeter("metric.arc_sim_A_target"),
            "metric/identity_direction_cos": AverageMeter("metric.identity_direction_cos"),
            "metric/visible_direction_cos": AverageMeter("metric.visible_direction_cos"),
            "metric/visible_direction_mag": AverageMeter("metric.visible_direction_mag"),
            "metric/identity_shortcut_gate": AverageMeter("metric.identity_shortcut_gate"),
            "metric/identity_stall_gate": AverageMeter("metric.identity_stall_gate"),
            "metric/pair_route_gate": AverageMeter("metric.pair_route_gate"),
            "metric/pair_route_structure_need": AverageMeter("metric.pair_route_structure_need"),
            "metric/pair_route_regress_gate": AverageMeter("metric.pair_route_regress_gate"),
            "metric/pair_route_clean_gate": AverageMeter("metric.pair_route_clean_gate"),
            "metric/pair_route_carrier_gate": AverageMeter("metric.pair_route_carrier_gate"),
            "metric/region_decode_gate": AverageMeter("metric.region_decode_gate"),
            "metric/pair_difficulty": AverageMeter("metric.pair_difficulty"),
            "metric/pair_teacher_boost": AverageMeter("metric.pair_teacher_boost"),
            "metric/pair_natural_boost": AverageMeter("metric.pair_natural_boost"),
            "metric/pair_anon_damp": AverageMeter("metric.pair_anon_damp"),
            "metric/artifact_pressure": AverageMeter("metric.artifact_pressure"),
            "metric/artifact_natural_boost": AverageMeter("metric.artifact_natural_boost"),
            "metric/artifact_teacher_damp": AverageMeter("metric.artifact_teacher_damp"),
            "metric/artifact_anon_damp": AverageMeter("metric.artifact_anon_damp"),
            "metric/artifact_wrong_damp": AverageMeter("metric.artifact_wrong_damp"),
            "loss_geo/silh.hair": AverageMeter("val_silh_hair_loss"),
            "loss_geo/depth.head": AverageMeter("val_depth_head_loss"),
            "loss_geo/normal.head": AverageMeter("val_normal_head_loss"),
            "loss_pho/ssim.obj": AverageMeter("val_ssim_obj_loss"),
            "loss_pho/ssim.hair": AverageMeter("val_ssim_hair_loss"),
            "loss_pho/ssim.head": AverageMeter("val_ssim_head_loss"),
            "loss_reg/mesh.laplacian": AverageMeter("val_mesh_laplacian_loss"),
            "loss_reg/mesh.normal": AverageMeter("val_mesh_normal_loss"),
            "loss_reg/mesh.edges": AverageMeter("val_mesh_edges_loss"),
            "loss_reg/mesh.vscale": AverageMeter("val_mesh_vscale_loss"),
            "loss_reg/silh.solid_hair": AverageMeter("val_silh_solid_hair_loss"),
            "metric/teacher_hit_rate": AverageMeter("metric.teacher_hit_rate"),
            "metric/teacher_fallback_rate": AverageMeter("metric.teacher_fallback_rate"),
            "metric/teacher_missing_rate": AverageMeter("metric.teacher_missing_rate"),
        }

    def set_train(self):
        """Convert models to training mode"""
        self._in_eval = False
        self.hairwrapper.set_train()
        self.facewrapper.set_train()

    def set_eval(self):
        """Convert models to evaluation mode"""
        self._in_eval = True
        self.hairwrapper.set_eval()
        self.facewrapper.set_eval()

    def update_stage(self):
        if self.stage != "crypto":
            raise ValueError(f"KeyAvatar supports only crypto stage, got {self.stage!r}.")

    def train(self, train_loader, val_loader, show_time=False):
        torch.cuda.empty_cache()
        max_steps = int(self.config.get("training.max_steps", 0) or 0)
        while self.current_epoch <= self.config["training.epochs"]:
            if max_steps > 0 and self.global_step >= max_steps:
                self.logger.info(
                    "Reached training.max_steps=%d before starting epoch %d, stop training.",
                    max_steps,
                    self.current_epoch,
                )
                break

            self.update_stage()
            success = self.train_epoch(train_loader, val_loader, show_time, max_steps=max_steps)
            if not success:
                return

            self.scheduler.step()
            self.logger.info("Epoch finished, average losses: ")
            for v in self.train_losses.values():
                self.logger.info("    {}".format(v))

            if max_steps > 0 and self.global_step >= max_steps:
                checkpoint_path = os.path.join(self.config["local_workspace"], "checkpoint_latest.pth")
                if os.path.exists(checkpoint_path):
                    os.remove(checkpoint_path)
                self.save_ckpt(checkpoint_path)
                self.logger.info(
                    "Reached training.max_steps=%d, saved latest checkpoint at %s and stop training.",
                    max_steps,
                    checkpoint_path,
                )
                break

            self.current_epoch += 1

    def set_data(self, items):
        self.batch_size = items["view"].shape[0]

        self.view.resize_as_(items["view"]).copy_(items["view"])
        self.img.resize_as_(items["img"]).copy_(items["img"])

        self.mask["full"].resize_as_(items["obj_mask"]).copy_(items["obj_mask"])
        self.mask["hair"].resize_as_(items["hair_mask"]).copy_(items["hair_mask"])
        self.mask["head"].resize_as_(items["head_mask"]).copy_(items["head_mask"])
        self.mask["erode_hair"].resize_as_(items["erode_hair_mask"]).copy_(items["erode_hair_mask"])
        if self.stage == "crypto" and bool(self.config.get("crypto.exclude_hair_from_crypto_loss", True)):
            self.mask["head"].mul_(1.0 - torch.clamp(self.mask["hair"].float(), min=0.0, max=1.0))

        self.depth_map.resize_as_(items["depth_map"]).copy_(items["depth_map"])


        self.flame_params = {}
        frame_idx = items["frame_idx"]
        for key, val in self.all_flame_params.items():
            if key == "shape":
                self.flame_params[key] = val.expand(self.batch_size, -1)
            else:
                self.flame_params[key] = val[frame_idx]


        self.camera = []
        for i in range(self.batch_size):
            camera = Camera(
                R=items["w2c"][i, :3, :3],
                t=items["w2c"][i, :3, 3],
                intr=items["intr"][i],
                zfar=100.0,
                znear=0.01,
                img_h=self.img_h,
                img_w=self.img_w,
                name=items["cam"][i],
            )
            self.camera.append(camera)
        self.proj_R = items["proj_w2c"][:, :3, :3].float().cuda()
        self.proj_t = items["proj_w2c"][:, :3, 3].float().cuda()
        self.intr = items["intr"].float().cuda()
        self.intr[:, 0, 0] *= -1

        self.name = items["name"]

        self.buffer.pop("teacher_img", None)
        self.buffer.pop("teacher_hit_rate", None)
        self.buffer.pop("teacher_fallback_rate", None)
        self.buffer.pop("teacher_missing_rate", None)


        if self.config.get("crypto.teacher_dir", None) and (len(self.teacher_map) > 0 or len(self.teacher_map_name) > 0):
            frame_idx = items["frame_idx"]
            cam_idx = items.get("cam_idx", None)
            cams = items.get("cam", None)
            if isinstance(frame_idx, torch.Tensor):
                frame_idx = frame_idx.detach().cpu().numpy()
            if isinstance(cam_idx, torch.Tensor):
                cam_idx = cam_idx.detach().cpu().numpy()


            names = items.get("name", None)
            if names is None:
                names = [None] * self.batch_size
            elif isinstance(names, (list, tuple)):
                pass
            else:

                try:
                    names = list(names)
                except Exception:
                    names = [None] * self.batch_size

            imgs = []
            hit = 0
            fallback = 0
            missing = 0


            eval_allow_nearest = bool(self.config.get("crypto.teacher_eval_allow_nearest", False))
            teacher_strict_match = bool(self.config.get("crypto.teacher_strict_match", False))
            train_allow_frame_fallback = bool(self.config.get("crypto.teacher_train_allow_frame_fallback", True))
            train_allow_nearest = bool(self.config.get("crypto.teacher_train_allow_nearest", True))
            eval_allow_frame_fallback = bool(self.config.get("crypto.teacher_eval_allow_frame_fallback", True))
            if teacher_strict_match:
                train_allow_frame_fallback = False
                train_allow_nearest = False
                eval_allow_frame_fallback = False
                eval_allow_nearest = False
            for b in range(self.batch_size):
                path = None
                name = names[b]
                if isinstance(name, bytes):
                    name = name.decode("utf-8")
                if isinstance(name, str):
                    norm = os.path.basename(name)
                    if norm.lower().endswith(".png"):
                        norm = norm[:-4]

                    candidates = [norm]
                    if "__" in norm:
                        candidates.append(norm.split("__")[-1])
                    m_tail = re.search(r"(\d+_\d+)$", norm)
                    if m_tail:
                        candidates.append(m_tail.group(1))

                    try:
                        fidx = int(frame_idx[b])
                        cidx = None
                        if cam_idx is not None:
                            cidx = int(cam_idx[b])
                        elif cams is not None:
                            c = cams[b]
                            if isinstance(c, bytes):
                                c = c.decode("utf-8")
                            if isinstance(c, str):
                                m_cam = re.search(r"(\d+)$", c)
                                if m_cam:
                                    cidx = int(m_cam.group(1))
                        if cidx is not None:
                            candidates.append(f"{fidx:05d}_{cidx:02d}")
                            candidates.append(f"{fidx}_{cidx}")
                    except Exception:
                        pass


                    seen = set()
                    uniq_candidates = []
                    for cand in candidates:
                        if cand not in seen:
                            uniq_candidates.append(cand)
                            seen.add(cand)

                    for cand in uniq_candidates:
                        if cand in self.teacher_map_name:
                            path = self.teacher_map_name[cand]
                            hit += 1
                            break
                if path is None:
                    idx = int(frame_idx[b])
                    allow_frame_fallback = eval_allow_frame_fallback if self._in_eval else train_allow_frame_fallback
                    allow_nearest = eval_allow_nearest if self._in_eval else train_allow_nearest
                    if allow_frame_fallback and idx in self.teacher_map:
                        path = self.teacher_map[idx]
                        fallback += 1
                    elif allow_nearest and len(self.teacher_map) > 0:
                        keys = sorted(self.teacher_map.keys())
                        idx = min(keys, key=lambda x: abs(x - idx))
                        path = self.teacher_map[idx]
                        fallback += 1

                if path is None:


                    img = self.img[b].detach().cpu().numpy().astype(np.float32)
                    missing += 1
                else:
                    img = cv2.imread(path)
                    img = cv2.resize(img, (self.img_w, self.img_h))
                    img = img.astype(np.float32) / 255.0
                imgs.append(img)

            if self._in_eval and hit == 0 and fallback == 0:
                teacher = None
            else:
                teacher = torch.from_numpy(np.stack(imgs, axis=0)).float().cuda()
                self.buffer["teacher_img"] = teacher
                if bool(self.config.get("crypto.teacher_face_only", False)):
                    face_bg = self.config.get("crypto.teacher_face_bg_mode", "source")
                    teacher_face_img, teacher_face_mask = self._build_face_only_teacher_ref(
                        teacher, source_img=self.img, bg_mode=face_bg
                    )
                    self.buffer["teacher_img_raw"] = teacher
                    self.buffer["teacher_face_img"] = teacher_face_img
                    self.buffer["teacher_face_mask"] = teacher_face_mask

            B = max(1, self.batch_size)
            dev = self.img.device
            fb_rate = fallback / B
            miss_rate = missing / B
            if self.stage == "crypto" and bool(self.config.get("crypto.teacher_fail_on_bad_match", False)):
                max_fb = float(self.config.get("crypto.teacher_max_fallback_rate", 0.0))
                max_miss = float(self.config.get("crypto.teacher_max_missing_rate", 0.0))
                if fb_rate > max_fb + 1e-8 or miss_rate > max_miss + 1e-8:
                    raise RuntimeError(
                        "[TEACHER_MATCH] Bad teacher coverage in crypto stage: "
                        f"hit={hit / B:.4f} fallback={fb_rate:.4f} missing={miss_rate:.4f}; "
                        f"limits fallback<={max_fb:.4f}, missing<={max_miss:.4f}. "
                        "Fix teacher_seq naming/coverage or disable strict teacher matching explicitly."
                    )
            self.buffer["teacher_hit_rate"] = torch.tensor(hit / B, device=dev)
            self.buffer["teacher_fallback_rate"] = torch.tensor(fb_rate, device=dev)
            self.buffer["teacher_missing_rate"] = torch.tensor(miss_rate, device=dev)

    def load_cameras(self, T_c2w, items):
        """Used to render free views"""
        for key, val in items.items():
            if isinstance(val, np.ndarray):
                items[key] = torch.from_numpy(val).cuda()

        self.camera = []
        for i in range(T_c2w.shape[0]):
            w2c = torch.from_numpy(np.linalg.inv(T_c2w[i])).float().cuda()
            camera = Camera(
                R=w2c[:3, :3],
                t=w2c[:3, 3],
                intr=items["intr"][i],
                zfar=100.0,
                znear=0.01,
                img_h=self.img_h,
                img_w=self.img_w,
                name=items["cam"][i],
            )
            self.camera.append(camera)

        views = []
        for c2w in T_c2w:
            campos = c2w[:3, 3]
            view = campos / np.linalg.norm(campos)
            views.append(np.tile(view, (8, 8, 1)).transpose((2, 0, 1)))
        self.view = torch.from_numpy(np.stack(views, axis=0)).float().cuda()

    def init_all_flame_params(self, flame_params):

        T = max(list(flame_params.keys())) + 1
        m_id = min(list(flame_params.keys()))
        self.all_flame_params = {
            "shape": torch.from_numpy(flame_params[m_id]["shape"])[None],
            "expr": torch.zeros([T, flame_params[m_id]["expr"].shape[1]]),
            "rotation": torch.zeros([T, 3]),
            "neck_pose": torch.zeros([T, 3]),
            "jaw_pose": torch.zeros([T, 3]),
            "eyes_pose": torch.zeros([T, 6]),
            "translation": torch.zeros([T, 3]),
        }

        for i, param in flame_params.items():
            self.all_flame_params["expr"][i] = torch.from_numpy(param["expr"])
            self.all_flame_params["rotation"][i] = torch.from_numpy(param["rotation"])
            self.all_flame_params["neck_pose"][i] = torch.from_numpy(param["neck_pose"])
            self.all_flame_params["jaw_pose"][i] = torch.from_numpy(param["jaw_pose"])
            self.all_flame_params["eyes_pose"][i] = torch.from_numpy(param["eyes_pose"])
            self.all_flame_params["translation"][i] = torch.from_numpy(param["translation"])

        for k, v in self.all_flame_params.items():
            self.all_flame_params[k] = v.float().cuda()

        optimize_params = self.config.get("flame.optimize_params", False)
        if (not self.is_val) and optimize_params:
            flame_lrs = {"shape": 1e-5, "expr": 1e-3, "pose": 1e-5, "translation": 1e-6}


            self.all_flame_params["shape"].requires_grad = True
            param_shape = {
                "params": [self.all_flame_params["shape"]],
                "lr": flame_lrs["shape"],
                "name": "head.flame_shape",
            }
            self.optimizer.add_param_group(param_shape)


            self.all_flame_params["expr"].requires_grad = True
            param_expr = {"params": [self.all_flame_params["expr"]], "lr": flame_lrs["expr"], "name": "head.flame_expr"}
            self.optimizer.add_param_group(param_expr)


            self.all_flame_params["rotation"].requires_grad = True
            self.all_flame_params["neck_pose"].requires_grad = True
            self.all_flame_params["jaw_pose"].requires_grad = True
            self.all_flame_params["eyes_pose"].requires_grad = True
            params = [
                self.all_flame_params["rotation"],
                self.all_flame_params["neck_pose"],
                self.all_flame_params["jaw_pose"],
                self.all_flame_params["eyes_pose"],
            ]
            param_pose = {"params": params, "lr": flame_lrs["pose"], "name": "head.flame_pose"}
            self.optimizer.add_param_group(param_pose)


            self.all_flame_params["translation"].requires_grad = True
            param_trans = {
                "params": [self.all_flame_params["translation"]],
                "lr": flame_lrs["translation"],
                "name": "head.flame_trans",
            }
            self.optimizer.add_param_group(param_trans)

    def load_all_flame_params(self, all_flame_params):
        self.all_flame_params = {k: torch.from_numpy(v).float().cuda() for k, v in all_flame_params.items()}

    def load_flame_params(self, flame_params):
        """Used to driving from another flame params"""
        self.flame_params = flame_params
        for key, val in flame_params.items():
            if isinstance(val, np.ndarray):
                self.flame_params[key] = torch.from_numpy(val).float().cuda()
            elif isinstance(val, torch.Tensor):
                self.flame_params[key] = val.float().cuda()

    def neural2rgb(self, neural_features, valid):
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

    def compare_depth(self, hair_depth, head_depth):
        hair_nz, head_nz = (
            torch.ones_like(hair_depth).cuda() * 1e10,
            torch.ones_like(head_depth).cuda() * 1e10,
        )
        valid_hair, valid_head = hair_depth > 0, head_depth > 0
        hair_nz[valid_hair] = hair_depth[valid_hair]
        head_nz[valid_head] = head_depth[valid_head]
        hair_mask = (head_nz > hair_nz).int()

        return hair_mask

    def fuse(self, rasterized_hair, rasterized_face, is_val=False, branch="enc"):
        """To fuse hair image and head image"""

        gsdepth = self.config.get("ab.gsdepth", False)
        hardblend = self.config.get("ab.hardblend", False)
        usemorph = self.config.get("training.usemorph", False)

        has_face = rasterized_face is not None
        has_hair = rasterized_hair is not None
        need_fusion = has_hair and has_face
        assert has_face or has_hair, "Please render face, or hair, or both of them. "

        outputs = {}

        if has_hair:
            rendered_hair = rasterized_hair["render"].permute((0, 2, 3, 1))


        if has_face:
            valid_pixels = rasterized_face["valid_nograd"]
            s_id = 3 if self.xyz_cond else 0
            rasterized_xyz, rasterized_uv = (
                rasterized_face["neural_img"][..., :s_id],
                rasterized_face["neural_img"][..., s_id : s_id + 2],
            )
            if rasterized_xyz.shape[-1] >= 3:
                rasterized_xyz_map = rasterized_xyz[..., :3]
            else:
                rasterized_xyz_map = torch.zeros(
                    (*valid_pixels.shape, 3),
                    device=valid_pixels.device,
                    dtype=rasterized_uv.dtype,
                )
            tex_ch = self.config["training.tex_ch"] if self.neural else 3
            neural_features = rasterized_face["neural_features"]
            neural_features_id = rasterized_face.get("neural_features_id", None)
            neural_features_nat = rasterized_face.get("neural_features_nat", None)
            rasterized_features = F.grid_sample(neural_features, rasterized_uv, mode="bilinear", align_corners=True)

            valid_xyz = rasterized_xyz[valid_pixels]
            valid_uv = rasterized_uv[valid_pixels]
            valid_features = rasterized_features.permute((0, 2, 3, 1))[valid_pixels]
            valid_tex = valid_features[..., :tex_ch]
            valid_basic_tex = valid_features[..., tex_ch:]
            valid_pixel_idx = torch.nonzero(valid_pixels, as_tuple=False)
            valid_batch_idx = valid_pixel_idx[:, 0] if valid_pixel_idx.numel() > 0 else None
            rendered_face_id = None
            rendered_face_nat = None


            pair_code = rasterized_face.get("pair_code", None)
            pair_adapter_enable = bool(rasterized_face.get("pair_adapter_enable", False))
            pair_strength_main = 0.0
            pair_strength_id = 0.0
            pair_strength_nat = 0.0
            if pair_adapter_enable:
                if branch == "enc":
                    pair_strength_main = float(self.config.get("crypto.pair_adapter_enc_strength", 1.0))
                    pair_strength_id = float(self.config.get("crypto.pair_adapter_enc_id_strength", 1.0))
                    pair_strength_nat = float(self.config.get("crypto.pair_adapter_enc_nat_strength", 0.0))
                elif branch == "wrong":
                    pair_strength_main = float(self.config.get("crypto.pair_adapter_wrong_strength", 0.30))
                    pair_strength_id = float(self.config.get("crypto.pair_adapter_wrong_id_strength", 0.25))
                    pair_strength_nat = float(self.config.get("crypto.pair_adapter_wrong_nat_strength", 0.0))
                else:
                    pair_strength_main = float(self.config.get("crypto.pair_adapter_dec_strength", 0.0))
                    pair_strength_id = float(self.config.get("crypto.pair_adapter_dec_id_strength", 0.0))
                    pair_strength_nat = float(self.config.get("crypto.pair_adapter_dec_nat_strength", 0.0))

            region_core_valid = None
            region_transition_valid = None


            if self.neural:
                rendered_face = self.facewrapper.feats2rgbs(
                    valid_xyz,
                    valid_uv,
                    valid_tex,
                    valid_pixels,
                    valid_batch_idx=valid_batch_idx,
                    pair_code=pair_code,
                    pair_strength=pair_strength_main,
                    decoder_role="main",
                    region_core_valid=region_core_valid,
                    region_transition_valid=region_transition_valid,
                )
                rendered_basic_face = self.facewrapper.feats2rgbs(
                    valid_xyz,
                    valid_uv,
                    valid_basic_tex,
                    valid_pixels,
                    decoder_role="main",
                    region_core_valid=region_core_valid,
                    region_transition_valid=region_transition_valid,
                )
                if neural_features_id is not None:
                    rasterized_features_id = F.grid_sample(
                        neural_features_id, rasterized_uv, mode="bilinear", align_corners=True
                    )
                    valid_features_id = rasterized_features_id.permute((0, 2, 3, 1))[valid_pixels]
                    valid_tex_id = valid_features_id[..., :tex_ch]
                    rendered_face_id = self.facewrapper.feats2rgbs(
                        valid_xyz,
                        valid_uv,
                        valid_tex_id,
                        valid_pixels,
                        valid_batch_idx=valid_batch_idx,
                        pair_code=pair_code,
                        pair_strength=pair_strength_id,
                        decoder_role="id",
                    )
                if neural_features_nat is not None:
                    rasterized_features_nat = F.grid_sample(
                        neural_features_nat, rasterized_uv, mode="bilinear", align_corners=True
                    )
                    valid_features_nat = rasterized_features_nat.permute((0, 2, 3, 1))[valid_pixels]
                    valid_tex_nat = valid_features_nat[..., :tex_ch]
                    rendered_face_nat = self.facewrapper.feats2rgbs(
                        valid_xyz,
                        valid_uv,
                        valid_tex_nat,
                        valid_pixels,
                        valid_batch_idx=valid_batch_idx,
                        pair_code=pair_code,
                        pair_strength=pair_strength_nat,
                        decoder_role="nat",
                    )
            else:
                B, H, W = valid_pixels.shape
                rendered_face = torch.ones((B, H, W, 3)).float().cuda()
                rendered_face[valid_pixels] = valid_tex

                rendered_basic_face = torch.ones((B, H, W, 3)).float().cuda()
                rendered_basic_face[valid_pixels] = valid_basic_tex
                if neural_features_id is not None:
                    rendered_face_id = torch.ones((B, H, W, 3)).float().cuda()
                    rendered_face_id[valid_pixels] = valid_features[..., :3]
                if neural_features_nat is not None:
                    rendered_face_nat = torch.ones((B, H, W, 3)).float().cuda()
                    rendered_face_nat[valid_pixels] = valid_features[..., :3]


        if need_fusion:
            hair_depth = rasterized_hair["near_z"] if not gsdepth else rasterized_hair["depth"]
            head_depth = rasterized_face["depth"]

            hair_mask = self.compare_depth(hair_depth, head_depth)


            if is_val:
                if self.alter_hair:
                    processed_hair_mask = hair_mask
                else:
                    processed_hair_mask = self.compare_depth(rasterized_hair["near_z2"], head_depth)

                processed_hair_mask = erosion(processed_hair_mask.unsqueeze(1), torch.ones(3, 3).cuda())
                processed_hair_mask = dilation(processed_hair_mask, torch.ones(3, 3).cuda())
                processed_hair_mask = dilation(processed_hair_mask, torch.ones(5, 5).cuda())
                processed_hair_mask = erosion(processed_hair_mask, torch.ones(5, 5).cuda())
                processed_hair_mask = processed_hair_mask[:, 0]
            else:
                processed_hair_mask = hair_mask


                if usemorph:


                    if self.stage == "crypto":
                        processed_hair_mask = dilation(processed_hair_mask.unsqueeze(1), torch.ones(3, 3).cuda())
                        processed_hair_mask = erosion(processed_hair_mask, torch.ones(3, 3).cuda())
                        close_k = int(self.config.get("crypto.hairmask_close_k", 5))
                        if close_k > 3:
                            if close_k % 2 == 0:
                                close_k += 1
                            close_k = min(close_k, 9)
                            processed_hair_mask = dilation(processed_hair_mask, torch.ones(close_k, close_k).cuda())
                            processed_hair_mask = erosion(processed_hair_mask, torch.ones(close_k, close_k).cuda())
                        processed_hair_mask = processed_hair_mask[:, 0]
                    else:
                        processed_hair_mask = erosion(processed_hair_mask.unsqueeze(1), torch.ones(3, 3).cuda())
                        processed_hair_mask = dilation(processed_hair_mask, torch.ones(3, 3).cuda())
                        processed_hair_mask = processed_hair_mask[:, 0]


            blur_k = int(self.config.get("training.hairmask_blur_k", 5))
            if blur_k < 1:
                blur_k = 1
            if blur_k % 2 == 0:
                blur_k += 1
            blur_sigma = float(self.config.get("training.hairmask_blur_sigma", 1.2 if self.stage == "crypto" else 1.5))
            blur_sigma = max(0.1, blur_sigma)

            processed_hair_mask = gaussian_blur2d(
                processed_hair_mask[:, None].float(), kernel_size=(blur_k, blur_k), sigma=(blur_sigma, blur_sigma)
            )[:, 0]

            if self.stage == "crypto" and self.config.get("crypto.harden_hairmask", True):
                gamma = float(self.config.get("crypto.hairmask_gamma", 1.8))
                gamma = max(1.0, gamma)
                processed_hair_mask = torch.clamp(processed_hair_mask, 0.0, 1.0).pow(gamma)

                floor = float(self.config.get("crypto.hairmask_floor", 0.0))
                if floor > 0.0:
                    floor = min(floor, 0.4)
                    processed_hair_mask = torch.clamp((processed_hair_mask - floor) / (1.0 - floor + 1e-6), 0.0, 1.0)

            if self.stage == "crypto" and bool(self.config.get("crypto.hairmask_seam_sharpen_enable", False)):


                seam_low = float(self.config.get("crypto.hairmask_seam_sharpen_low", 0.34))
                seam_high = float(self.config.get("crypto.hairmask_seam_sharpen_high", 0.66))
                processed_hair_mask = self._soft_threshold_mask(processed_hair_mask, seam_low, seam_high)
                post_blur_k = int(self.config.get("crypto.hairmask_seam_post_blur_k", 0))
                if post_blur_k > 1:
                    processed_hair_mask = self._avg_blur_mask(processed_hair_mask, post_blur_k)
                    processed_hair_mask = torch.clamp(processed_hair_mask, 0.0, 1.0)

            if hardblend:
                outputs["raster_hairmask"] = processed_hair_mask
            else:
                outputs["raster_hairmask"] = rasterized_hair["silhoutte"] * processed_hair_mask

            outputs["raster_headmask"] = torch.clip(
                rasterized_face["valid_nograd"].float() - outputs["raster_hairmask"], min=0.0, max=1.0
            )
            outputs["fullmask"] = outputs["raster_headmask"] + outputs["raster_hairmask"]

            head_part = outputs["raster_headmask"][..., None].expand(-1, -1, -1, 3)
            hair_part = outputs["raster_hairmask"][..., None].expand(-1, -1, -1, 3)
            render_fuse = head_part * rendered_face + hair_part * rendered_hair

            bg = torch.ones_like(render_fuse).float().cuda()
            render_fuse = (1 - outputs["fullmask"])[..., None] * bg + render_fuse
        else:
            render_fuse = rendered_face if has_face else rendered_hair


        outputs["render_hair"] = rendered_hair if has_hair else None
        outputs["render_face"] = rendered_face if has_face else None
        outputs["render_face_id"] = rendered_face_id if has_face else None
        outputs["render_face_nat"] = rendered_face_nat if has_face else None
        outputs["render_basic_face"] = rendered_basic_face if has_face else None
        outputs["render_fuse"] = render_fuse
        outputs["neural_features_id"] = rasterized_face.get("neural_features_id", None) if has_face else None
        outputs["neural_features_nat"] = rasterized_face.get("neural_features_nat", None) if has_face else None
        outputs["raster_xyz"] = rasterized_xyz_map if has_face else None
        outputs["raster_uv"] = rasterized_uv if has_face else None
        outputs["head_verts_refine"] = rasterized_face.get("head_verts_refine", None) if has_face else None
        outputs["head_verts_flame"] = rasterized_face.get("head_verts_flame", None) if has_face else None
        outputs["geo_shift"] = rasterized_face.get("geo_shift", None) if has_face else None
        outputs["geo_dec_residual"] = rasterized_face.get("geo_dec_residual", None) if has_face else None
        outputs["flame_warp_shift"] = rasterized_face.get("flame_warp_shift", None) if has_face else None
        outputs["geo_delta"] = rasterized_face.get("geo_delta", None) if has_face else None
        outputs["flame_warp_delta"] = rasterized_face.get("flame_warp_delta", None) if has_face else None
        outputs["identity_carrier_delta"] = (
            rasterized_face.get("identity_carrier_delta", None) if has_face else None
        )
        outputs["region_identity_delta"] = (
            rasterized_face.get("region_identity_delta", None) if has_face else None
        )
        outputs["precrypto_features_id"] = (
            rasterized_face.get("precrypto_features_id", None) if has_face else None
        )
        outputs["hair_depth"] = rasterized_hair["depth"] if has_hair else None
        outputs["head_depth"] = rasterized_face["depth"] if has_face else None
        outputs["hair_silhoutte"] = rasterized_hair["silhoutte"] if has_hair else None
        outputs["occlussion_mask"] = hair_mask if need_fusion else None
        outputs["head_geomap"] = rasterized_face["rgba"][..., :3] if has_face else None

        if not self.config["bald"]:
            outputs["raster_hairmask"] = None if "raster_hairmask" not in outputs else outputs["raster_hairmask"]
            outputs["raster_headmask"] = None if "raster_headmask" not in outputs else outputs["raster_headmask"]
            outputs["fullmask"] = None if "fullmask" not in outputs else outputs["fullmask"]
        else:
            outputs["raster_hairmask"] = None
            outputs["raster_headmask"] = None
            outputs["fullmask"] = torch.clip(rasterized_face["valid_nograd"].float(), min=0.0, max=1.0)


        return outputs

    def remap_tex_from_2dmask(self, verts, input_img, face_ids):
        B, N_v, _ = verts.shape
        C = input_img.shape[-1]

        verts_cam = self.transform(verts, self.proj_R, self.proj_t)
        verts_proj = verts_cam.bmm(self.intr.transpose(1, 2))
        coords_screen = verts_proj[:, :, :2] / verts_proj[:, :, 2:]

        ver_XY = coords_screen[0].unsqueeze(1).detach().cpu().numpy()
        unwrap_uv_idx_v_idx = self.uv2verts_ids.astype(np.float32)
        unwrap_uv_idx_bw = self.uv2verts_bw.astype(np.float32)


        uv_ver_map_y0 = unwrap_uv_idx_v_idx[:, :, 0].astype(np.float32)
        uv_ver_map_y1 = unwrap_uv_idx_v_idx[:, :, 1].astype(np.float32)
        uv_ver_map_y2 = unwrap_uv_idx_v_idx[:, :, 2].astype(np.float32)
        uv_ver_map_x = np.zeros_like(uv_ver_map_y0).astype(np.float32)

        uv_XY_0 = cv2.remap(ver_XY, uv_ver_map_x, uv_ver_map_y0, cv2.INTER_NEAREST)
        uv_XY_1 = cv2.remap(ver_XY, uv_ver_map_x, uv_ver_map_y1, cv2.INTER_NEAREST)
        uv_XY_2 = cv2.remap(ver_XY, uv_ver_map_x, uv_ver_map_y2, cv2.INTER_NEAREST)
        uv_XY = (
            uv_XY_0 * unwrap_uv_idx_bw[:, :, 0:1]
            + uv_XY_1 * unwrap_uv_idx_bw[:, :, 1:2]
            + uv_XY_2 * unwrap_uv_idx_bw[:, :, 2:3]
        )

        remap_tex = cv2.remap(input_img.astype(np.float32), uv_XY[:, :, 0], uv_XY[:, :, 1], cv2.INTER_LINEAR)
        remap_tex = np.clip(remap_tex, 0.0, 255.0)

        ver_vis_mask = np.zeros((N_v, 1, 1)).astype(np.float32)
        vis_vert_ids = list(set(self.facewrapper.flame_dec.faces[face_ids].reshape(-1).tolist()))
        vis_vert_ids.sort()
        ver_vis_mask[vis_vert_ids] = 1.0
        remap_vis_mask0 = cv2.remap(ver_vis_mask, uv_ver_map_x, uv_ver_map_y0, cv2.INTER_NEAREST)
        remap_vis_mask1 = cv2.remap(ver_vis_mask, uv_ver_map_x, uv_ver_map_y1, cv2.INTER_NEAREST)
        remap_vis_mask2 = cv2.remap(ver_vis_mask, uv_ver_map_x, uv_ver_map_y2, cv2.INTER_NEAREST)
        remap_vis_mask = (
            remap_vis_mask0 * unwrap_uv_idx_bw[:, :, 0]
            + remap_vis_mask1 * unwrap_uv_idx_bw[:, :, 1]
            + remap_vis_mask2 * unwrap_uv_idx_bw[:, :, 2]
        )
        thres = 0.5
        if C == 1:
            remap_vis_mask = (remap_vis_mask > thres).astype(np.float32)
        else:
            remap_vis_mask = img2mask(remap_vis_mask, thre=thres)

        remap_tex = remap_tex * remap_vis_mask

        return remap_tex

    def transform(self, pts, R, t):
        translation = deepcopy(t)
        if len(translation.shape) == 2:
            translation = translation[:, None]
        R_inv = R.transpose(1, 2)

        return pts.bmm(R_inv) + translation

    def _normalize_key(self, key):
        """Normalize key magnitude for stable crypto modulation."""
        if key is None:
            return None
        if bool(self.config.get("crypto.key_post_norm", True)):
            key = F.normalize(key, dim=-1)
        key_scale = float(self.config.get("crypto.key_scale", 1.0))
        if key_scale != 1.0:
            key = key * key_scale
        return key

    def _sample_target_seed(self, target_idx, batch_size, device):
        """Deterministically sample latent seed from target index."""
        seed_base = int(self.config.get("crypto.key_seed_base", 42))
        gen = torch.Generator(device=device)
        gen.manual_seed(seed_base + int(target_idx) * 10007)
        z = torch.randn(batch_size, self.keynet.fixed_z.shape[1], device=device, generator=gen)
        jitter_std = float(self.config.get("crypto.key_seed_jitter_std", 0.0))
        if jitter_std > 0:
            z = z + jitter_std * torch.randn_like(z)
        return z

    def _generate_wrong_key(self, key, target_idx=-1):
        """Generate a hard negative key to enforce key sensitivity."""
        batch_size = key.shape[0]
        device = key.device
        strategy = self.config.get("crypto.wrong_key_strategy", "auto")
        key_wrong = None
        wrong_target_idx = -1

        if strategy in ["near_perturb", "near_key", "key_perturb"]:
            eps = float(self.config.get("crypto.eval_near_key_eps", self.config.get("crypto.near_key_eps", 0.05)))
            eps = max(eps, 0.0)
            k_ref = F.normalize(key.detach(), dim=-1)
            noise = torch.randn_like(k_ref)
            noise = noise - (noise * k_ref).sum(-1, keepdim=True) * k_ref
            noise = F.normalize(noise + 1e-6 * torch.randn_like(noise), dim=-1)
            key_wrong = F.normalize(k_ref + eps * noise, dim=-1)
            wrong_target_idx = target_idx
        elif strategy in ["auto", "target_shift"] and len(getattr(self, "target_data", [])) > 1 and target_idx >= 0:

            shift = np.random.randint(1, len(self.target_data))
            wrong_target_idx = int((target_idx + shift) % len(self.target_data))
            if self.config.get("crypto.key_use_target_embedding", False) and getattr(self.keynet, "target_embedding", None) is not None:
                tid = torch.full((batch_size,), wrong_target_idx, device=device, dtype=torch.long)
                key_wrong = self.keynet.key_from_target_id(tid)
            else:
                z_wrong = self._sample_target_seed(wrong_target_idx, batch_size, device)
                key_wrong = self.keynet(z_wrong)
        elif strategy in ["auto", "roll"] and batch_size > 1:

            key_wrong = torch.roll(key.detach(), shifts=1, dims=0)
        else:

            z_rand = torch.randn(batch_size, self.keynet.fixed_z.shape[1], device=device)
            proj = (z_rand * key.detach()).sum(-1, keepdim=True) / (key.detach().pow(2).sum(-1, keepdim=True) + 1e-6)
            z_ortho = z_rand - proj * key.detach()
            key_wrong = self.keynet(z_ortho)


        min_l2 = float(self.config.get("crypto.wrong_key_min_l2", 0.60))
        if strategy in ["near_perturb", "near_key", "key_perturb"]:
            min_l2 = 0.0
        if min_l2 > 0 and key_wrong is not None:
            k_ref = F.normalize(key.detach(), dim=-1)
            k_wrong = F.normalize(key_wrong, dim=-1)
            l2 = torch.linalg.norm(k_wrong - k_ref, dim=-1, keepdim=True)
            need_push = l2 < min_l2
            if torch.any(need_push):

                ortho = k_wrong - (k_wrong * k_ref).sum(-1, keepdim=True) * k_ref
                ortho = F.normalize(ortho + 1e-6 * torch.randn_like(ortho), dim=-1)
                blend = torch.clamp((min_l2 - l2) / max(min_l2, 1e-6), 0.0, 1.0)
                pushed = F.normalize((1.0 - blend) * k_wrong + blend * ortho, dim=-1)
                k_wrong = torch.where(need_push.expand_as(k_wrong), pushed, k_wrong)
            key_wrong = k_wrong

        key_wrong = self._normalize_key(key_wrong)
        return key_wrong, wrong_target_idx

    def _build_pair_code(self, key, target_idx=-1):
        """Build pair-conditioned code for module-level FiLM adapter."""
        if key is None:
            return None
        if key.dim() == 1:
            key = key.unsqueeze(0)
        B = key.shape[0]
        device = key.device
        dtype = key.dtype


        src_id_raw = self.config.get("data.id", 0)
        try:
            src_id_num = float("".join([c for c in str(src_id_raw) if c.isdigit()]) or 0.0)
        except Exception:
            src_id_num = 0.0
        src_norm_den = max(float(self.config.get("crypto.pair_source_norm_den", 512.0)), 1.0)
        src_norm = float(src_id_num) / src_norm_den


        tgt_norm = 0.0
        n_targets = len(getattr(self, "target_data", []))
        if n_targets > 1 and target_idx is not None and int(target_idx) >= 0:
            tgt_norm = float(target_idx) / float(max(n_targets - 1, 1))

        src_col = torch.full((B, 1), src_norm, device=device, dtype=dtype)
        tgt_col = torch.full((B, 1), tgt_norm, device=device, dtype=dtype)
        pair_code = torch.cat([key, src_col, tgt_col], dim=-1)
        if bool(self.config.get("crypto.pair_adapter_detach_code", True)):
            pair_code = pair_code.detach()
        return pair_code

    def network_forward(self, is_val=False):

        if self.stage == "crypto":
            setattr(self.facewrapper, "crypto_global_step", int(self.global_step))

            target_idx = -1
            key = None
            if self.config.get("crypto.use_content_key", False):
                key = self._get_content_key(self.flame_params["shape"].shape[0])

            if key is None:
                if len(getattr(self, 'target_data', [])) > 0:

                    target_idx = np.random.randint(0, len(self.target_data))

                    bs = self.flame_params["shape"].shape[0]
                    dev = self.flame_params["shape"].device
                    if self.config.get("crypto.key_use_target_embedding", False) and getattr(self.keynet, "target_embedding", None) is not None:
                        tid = torch.full((bs,), target_idx, device=dev, dtype=torch.long)
                        key = self.keynet.key_from_target_id(tid)
                    else:
                        z = self._sample_target_seed(target_idx, bs, dev)
                        key = self.keynet(z)
                else:

                    key = self.keynet(self.keynet.fixed_z.expand(self.flame_params["shape"].shape[0], -1))
            key = self._normalize_key(key)
            pair_code_enc = self._build_pair_code(key, target_idx=target_idx)
            target_code_enc = self._get_target_identity_code(
                self.flame_params["shape"].shape[0],
            )
            target_flame_shape_enc = None
            if bool(self.config.get("crypto.flame_delta_warp_enable", False)):
                target_flame_shape_enc = self._target_shape_for_batch(
                    self.flame_params["shape"].shape[0],
                    self.flame_params["shape"].device,
                    self.flame_params["shape"].dtype,
                )


            rasterized_face_enc, rigid_trans_enc = self.facewrapper.render(
                self.camera, self.flame_params, self.view, [1.0, 1.0, 1.0],
                use_crypto=True,
                key=key,
                mode='encrypt',
                return_enc_features=True,
                pair_code=pair_code_enc,
                target_code=target_code_enc,
                target_flame_shape=target_flame_shape_enc,
                branch_tag="enc",
            )


            cached_textures = {
                "neural_texture": self.facewrapper.buffer["neural_texture"],
                "basic_tex": self.facewrapper.buffer["basic_tex"],
                "view_tex": self.facewrapper.buffer.get("view_tex", None),
                "dynamic_tex": self.facewrapper.buffer.get("dynamic_tex", None)
            }


            rasterized_hair_enc = None
            if self.config.get("pipe.use_hair", True):
                if self.stage == "crypto" and self.config.get("crypto.detach_hair_render", True):
                    with torch.no_grad():
                        rasterized_hair_enc = self.hairwrapper.render_with_trans(
                            self.camera, self.flame_params, rigid_trans_enc[:, :3, :3], rigid_trans_enc[:, :3, 3], [1.0, 1.0, 1.0]
                        )
                    rasterized_hair_enc = self._detach_tree(rasterized_hair_enc)
                else:
                    rasterized_hair_enc = self.hairwrapper.render_with_trans(
                        self.camera, self.flame_params, rigid_trans_enc[:, :3, :3], rigid_trans_enc[:, :3, 3], [1.0, 1.0, 1.0]
                    )
            outputs_enc = self.fuse(rasterized_hair_enc, rasterized_face_enc, is_val=is_val, branch="enc")
            outputs_enc = self._apply_nonface_passthrough(outputs_enc, ref_img=self.img, branch="enc")


            rasterized_face_dec, rigid_trans_dec = self.facewrapper.render(
                self.camera, self.flame_params, self.view, [1.0, 1.0, 1.0],
                use_crypto=True,
                key=key,
                mode='decrypt',
                cached_textures=cached_textures,
                cached_enc_features=rasterized_face_enc.get("enc_features", None),
                pair_code=pair_code_enc,
                target_code=target_code_enc,
                branch_tag="dec",
            )


            rasterized_hair_dec = None
            if self.config.get("pipe.use_hair", True):
                if self.stage == "crypto" and self.config.get("crypto.detach_hair_render", True):
                    with torch.no_grad():
                        rasterized_hair_dec = self.hairwrapper.render_with_trans(
                            self.camera, self.flame_params, rigid_trans_dec[:, :3, :3], rigid_trans_dec[:, :3, 3], [1.0, 1.0, 1.0]
                        )
                    rasterized_hair_dec = self._detach_tree(rasterized_hair_dec)
                else:
                    rasterized_hair_dec = self.hairwrapper.render_with_trans(
                        self.camera, self.flame_params, rigid_trans_dec[:, :3, :3], rigid_trans_dec[:, :3, 3], [1.0, 1.0, 1.0]
                    )
            outputs_dec = self.fuse(rasterized_hair_dec, rasterized_face_dec, is_val=is_val, branch="dec")
            outputs_dec = self._apply_nonface_passthrough(outputs_dec, ref_img=self.img, branch="dec")


            key_wrong, wrong_target_idx = self._generate_wrong_key(key, target_idx=target_idx)
            pair_code_wrong = self._build_pair_code(key_wrong, target_idx=wrong_target_idx)
            target_code_wrong = target_code_enc
            if not bool(self.config.get("crypto.target_aware_wrong_same_target", True)):
                target_code_wrong = self._get_target_identity_code(
                    self.flame_params["shape"].shape[0],
                    mode=str(self.config.get("crypto.target_aware_wrong_code_mode", "target")).lower(),
                )

            rasterized_face_wrong, rigid_trans_wrong = self.facewrapper.render(
                self.camera, self.flame_params, self.view, [1.0, 1.0, 1.0],
                use_crypto=True,
                key=key_wrong,
                mode='decrypt',
                cached_textures=cached_textures,
                cached_enc_features=rasterized_face_enc.get("enc_features", None),
                pair_code=pair_code_wrong,
                target_code=target_code_wrong,
                branch_tag="wrong",
            )
            rasterized_hair_wrong = None
            if self.config.get("pipe.use_hair", True):
                if self.stage == "crypto" and self.config.get("crypto.detach_hair_render", True):
                    with torch.no_grad():
                        rasterized_hair_wrong = self.hairwrapper.render_with_trans(
                            self.camera, self.flame_params, rigid_trans_wrong[:, :3, :3], rigid_trans_wrong[:, :3, 3], [1.0, 1.0, 1.0]
                        )
                    rasterized_hair_wrong = self._detach_tree(rasterized_hair_wrong)
                else:
                    rasterized_hair_wrong = self.hairwrapper.render_with_trans(
                        self.camera, self.flame_params, rigid_trans_wrong[:, :3, :3], rigid_trans_wrong[:, :3, 3], [1.0, 1.0, 1.0]
                    )
            outputs_wrong = self.fuse(rasterized_hair_wrong, rasterized_face_wrong, is_val=is_val, branch="wrong")
            outputs_wrong = self._apply_nonface_passthrough(outputs_wrong, ref_img=self.img, branch="wrong")


            return {
                "enc": outputs_enc,
                "dec": outputs_dec,
                "key": key,
                "key_wrong": key_wrong,
                "target_idx": target_idx,
                "wrong_target_idx": wrong_target_idx,
                "wrong": outputs_wrong
            }

        raise ValueError(f"KeyAvatar supports only crypto stage, got {self.stage!r}.")

    def update_x(self, lambda_name):
        return update_lambda(
            self.config["training.lambda_{}".format(lambda_name)],
            self.config["training.lambda_{}.slope".format(lambda_name)],
            self.config["training.lambda_{}.end".format(lambda_name)],
            self.global_step,
            self.config["training.lambda_{}.interval".format(lambda_name)],
        )

    def update_lambda(self):
        update_names = self.config["training.lambda_update_list"]
        for k, _ in self.all_lambdas.items():
            if k in update_names:
                self.all_lambdas[k] = self.update_x(k)

    def get_lambda(self, key):
        return self.all_lambdas.get(key, 0.0)


    def compute_loss(self, outputs):
        if self.stage != "crypto":
            raise ValueError(f"KeyAvatar supports only crypto stage, got {self.stage!r}.")
        return self.compute_crypto_losses(outputs)

    def log_training(self, epoch, step, global_step, dataset_length, loss_dict):
        loss = loss_dict["loss"]
        lr = self.scheduler.get_last_lr()[0]


        if self.stage == "crypto":
            def _item(key, default=0.0):
                v = loss_dict.get(key, None)
                if v is None:
                    return float(default)
                if torch.is_tensor(v):
                    return float(v.item())
                return float(v)

            self.logger.info(
                "stage [crypto] epoch [%.3d] step [%d/%d] global_step = %d loss = %.4f lr = %.6f\n"
                "        cycle=%.4f pixel=%.4f mid_id=%.4f cycle_id=%.4f away=%.4f capA=%.4f capB=%.4f\n"
                "        wrong=%.4f wrong_id=%.4f wrong_sim=%.4f wrong_anchor=%.4f wrong_cid=%.4f wrong_to_c=%.4f wrong_nat=%.4f spot=%.4f color=%.4f patch=%.4f patch_l=%.4f patch_g=%.4f struct=%.4f struct_l=%.4f struct_g=%.4f struct_e=%.4f skin=%.4f chroma=%.4f dchroma=%.4f wchroma=%.4f red=%.4f hl=%.4f dhl=%.4f whl=%.4f anon_hard=%.4f anon_floor=%.4f lpips=%.4f style=%.4f feat=%.4f feat_lp=%.4f id_bal=%.4f teacher_avoid=%.4f nonface=%.4f nonface_l1=%.4f eye_luma=%.4f eye_spec=%.4f eye_smooth=%.4f eye_gap=%.4f eye_dark=%.4f eye_blue=%.4f eye_short=%.4f eye_gate=%.4f\n"
                "        tv=%.4f boundary=%.4f enc_range=%.4f grad=%.4f dec_ssim=%.4f dec_lpips=%.4f dec_floor=%.4f dec_bnd=%.4f dec_rng=%.4f dec_sep=%.4f dec_sep_id=%.4f latent=%.4f reg_budget=%.4f vis_dir=%.4f geo_enc=%.4f geo_dec=%.4f geo_wrong=%.4f key_margin=%.4f key_orth=%.4f key_entropy=%.4f\n"
                "        sim: A_C=%.4f A_Ahat=%.4f A_Ahat_raw=%.4f crop_gap=%.4f A_wrong=%.4f A_B=%.4f A_target=%.4f C_target=%.4f C_mid=%.4f C_B=%.4f C_wrong=%.4f C_Ahat=%.4f\n"
                "        geo: shift_enc=%.4f warp=%.4f shift_wrong=%.4f | flame_delta: gate=%.4f ca=%.5f cb=%.5f ratio=%.4f cos=%.4f\n"
                "        carrier: global_l1=%.5f global_rms=%.5f global_max=%.5f region_l1=%.5f region_rms=%.5f region_max=%.5f region_tv=%.5f region_spike=%.3f\n"
                "        latent: cycle_l1=%.5f cycle_rms=%.5f cycle_max=%.5f enc_delta=%.5f | visible: cos=%.4f mag=%.5f\n"
                "        teacher: hit=%.4f fallback=%.4f missing=%.4f | key: l2=%.4f cos=%.4f ent=%.4f\n"
                "        adapt: anon=%.4f raw=%.4f over=%.4f over_gate=%.4f key_guard=%.4f nat=%.4f nat_recon=%.4f qual=%.4f recon=%.4f wrong=%.4f wrong_nat=%.4f t_guard=%.4f t_avoid=%.4f feat_cov=%.4f ac_rb=%.4f ac_best=%.4f art=%.4f art_nat=%.4f art_t=%.4f art_a=%.4f art_w=%.4f\n"
                "        phase: target=%.4f away=%.4f wrong=%.4f wrong2c=%.4f w2cgate=%.4f wrong_em=%.4f ac_rb=%.4f"
                % (
                    epoch,
                    step,
                    dataset_length,
                    self.global_step,
                    loss.item(),
                    lr,
                    _item("loss_crypto/cycle"),
                    _item("loss_crypto/target_pixel"),
                    _item("loss_crypto/mid_id"),
                    _item("loss_crypto/cycle_id"),
                    _item("loss_crypto/away"),
                    _item("loss_crypto/cap_src"),
                    _item("loss_crypto/cap_B"),
                    _item("loss_crypto/wrong_key"),
                    _item("loss_crypto/wrong_id"),
                    _item("loss_crypto/wrong_sim"),
                    _item("loss_crypto/wrong_anchor"),
                    _item("loss_crypto/wrong_c_id"),
                    _item("loss_crypto/wrong_to_c"),
                    _item("loss_crypto/wrong_natural"),
                    _item("loss_crypto/spot"),
                    _item("loss_crypto/color_outlier"),
                    _item("loss_crypto/patch_artifact"),
                    _item("metric/patch_luma_gap"),
                    _item("metric/patch_grad_gap"),
                    _item("loss_crypto/struct_artifact"),
                    _item("metric/struct_luma_gap"),
                    _item("metric/struct_grad_gap"),
                    _item("metric/struct_edge_gap"),
                    _item("loss_crypto/skin_tone"),
                    _item("loss_crypto/chroma_anchor"),
                    _item("loss_crypto/dec_chroma_anchor"),
                    _item("loss_crypto/wrong_chroma_anchor"),
                    _item("loss_crypto/red_balance"),
                    _item("loss_crypto/highlight"),
                    _item("loss_crypto/dec_highlight"),
                    _item("loss_crypto/wrong_highlight"),
                    _item("loss_crypto/anon_hard"),
                    _item("loss_crypto/anon_floor"),
                    _item("loss_crypto/lpips"),
                    _item("loss_crypto/style"),
                    _item("loss_crypto/feature_pixel"),
                    _item("loss_crypto/feature_lpips"),
                    _item("loss_crypto/id_balance"),
                    _item("loss_crypto/teacher_avoid"),
                    _item("loss_crypto/nonface_consistency"),
                    _item("metric/nonface_l1"),
                    _item("loss_crypto/eye_luma"),
                    _item("loss_crypto/eye_spec"),
                    _item("loss_crypto/eye_smooth"),
                    _item("metric/eye_luma_gap"),
                    _item("metric/eye_dark_gap"),
                    _item("metric/eye_blue_gap"),
                    _item("metric/eye_shortcut_pressure"),
                    _item("metric/eye_shortcut_gate", 1.0),
                    _item("loss_crypto/tv"),
                    _item("loss_crypto/boundary"),
                    _item("loss_crypto/enc_range"),
                    _item("loss_crypto/grad"),
                    _item("loss_crypto/dec_ssim"),
                    _item("loss_crypto/dec_lpips"),
                    _item("loss_crypto/dec_floor"),
                    _item("loss_crypto/dec_boundary"),
                    _item("loss_crypto/dec_range"),
                    _item("loss_crypto/dec_from_enc"),
                    _item("loss_crypto/dec_from_enc_id"),
                    _item("loss_crypto/latent_cycle"),
                    _item("loss_crypto/region_identity_budget"),
                    _item("loss_crypto/visible_direction"),
                    _item("loss_crypto/geo_enc"),
                    _item("loss_crypto/geo_dec"),
                    _item("loss_crypto/geo_wrong"),
                    _item("loss_crypto/key_margin"),
                    _item("loss_crypto/key_orth"),
                    _item("loss_crypto/key_entropy"),
                    _item("metric/arc_sim_A_C"),
                    _item("metric/arc_sim_A_Ahat"),
                    _item("metric/arc_sim_A_Ahat_raw"),
                    _item("metric/arc_sim_A_Ahat_crop_gap"),
                    _item("metric/arc_sim_A_wrong"),
                    _item("metric/arc_sim_A_B"),
                    _item("metric/arc_sim_A_target"),
                    _item("metric/arc_sim_C_target"),
                    _item("metric/arc_sim_C_mid"),
                    _item("metric/arc_sim_C_B"),
                    _item("metric/arc_sim_C_wrong"),
                    _item("metric/arc_sim_C_Ahat"),
                    _item("metric/geo_shift_enc"),
                    _item("metric/flame_warp_shift"),
                    _item("metric/geo_shift_wrong"),
                    _item("metric/flame_delta_gate"),
                    _item("metric/flame_delta_ca"),
                    _item("metric/flame_delta_cb"),
                    _item("metric/flame_delta_ratio"),
                    _item("metric/flame_delta_cos"),
                    _item("metric/identity_carrier_l1"),
                    _item("metric/identity_carrier_rms"),
                    _item("metric/identity_carrier_max"),
                    _item("metric/region_identity_l1"),
                    _item("metric/region_identity_rms"),
                    _item("metric/region_identity_max"),
                    _item("metric/region_identity_tv"),
                    _item("metric/region_identity_spike"),
                    _item("metric/latent_cycle_l1"),
                    _item("metric/latent_cycle_rms"),
                    _item("metric/latent_cycle_max"),
                    _item("metric/latent_encrypt_delta_l1"),
                    _item("metric/visible_direction_cos"),
                    _item("metric/visible_direction_mag"),
                    _item("metric/teacher_hit_rate"),
                    _item("metric/teacher_fallback_rate"),
                    _item("metric/teacher_missing_rate"),
                    _item("metric/key_l2"),
                    _item("metric/key_cos"),
                    _item("metric/key_entropy"),
                    _item("metric/anon_boost", 1.0),
                    _item("metric/anon_raw", 1.0),
                    _item("metric/anon_overshoot_pressure", 0.0),
                    _item("metric/anon_overshoot_gate", 1.0),
                    _item("metric/key_guard", 1.0),
                    _item("metric/natural_guard", 1.0),
                    _item("metric/natural_recon_boost", 1.0),
                    _item("metric/quality_guard", 1.0),
                    _item("metric/recon_boost", 1.0),
                    _item("metric/wrong_guard", 1.0),
                    _item("metric/wrong_natural_boost", 1.0),
                    _item("metric/target_guard", 1.0),
                    _item("metric/target_avoid_boost", 1.0),
                    _item("metric/feature_cov", 0.0),
                    _item("metric/ac_rebound", 0.0),
                    _item("metric/ac_best", 0.0),
                    _item("metric/artifact_pressure", 0.0),
                    _item("metric/artifact_natural_boost", 1.0),
                    _item("metric/artifact_teacher_damp", 1.0),
                    _item("metric/artifact_anon_damp", 1.0),
                    _item("metric/artifact_wrong_damp", 1.0),
                    _item("metric/target_phase", 1.0),
                    _item("metric/away_phase", 1.0),
                    _item("metric/wrong_phase", 1.0),
                    _item("metric/wrong_to_c_phase", 1.0),
                    _item("metric/wrong_to_c_safe_gate", 1.0),
                    _item("metric/wrong_emergency_phase", 0.0),
                    _item("metric/ac_rebound_phase", 0.0),
                )
            )

            if "metric/pair_route_gate" in loss_dict:
                self.logger.info(
                    "        route: pair_gate=%.4f struct_need=%.4f regress=%.4f clean_gate=%.4f carrier_gate=%.4f region_gate=%.4f decode_gate=%.4f stall=%.4f"
                    % (
                        _item("metric/pair_route_gate", 0.0),
                        _item("metric/pair_route_structure_need", 0.0),
                        _item("metric/pair_route_regress_gate", 0.0),
                        _item("metric/pair_route_clean_gate", 1.0),
                        _item("metric/pair_route_carrier_gate", 1.0),
                        _item("metric/region_carrier_gate", 1.0),
                        _item("metric/region_decode_gate", 1.0),
                        _item("metric/identity_stall_gate", 0.0),
                    )
                )


            for key, value in self.train_losses.items():
                if key not in loss_dict:
                    continue
                if self.tb_writer:
                    self.tb_writer.add_scalar(key, loss_dict[key].item(), global_step)
                value.update(loss_dict[key].item())
            return

        loss_rgb_obj = loss_dict["loss_pho/rgb.obj"]
        loss_rgb_hair = loss_dict["loss_pho/rgb.hair"]
        loss_rgb_head = loss_dict["loss_pho/rgb.head"]
        loss_rgb_basic_head = loss_dict["loss_pho/rgb.basic_head"]
        loss_silh_hair = loss_dict["loss_geo/silh.hair"]
        loss_depth_head = loss_dict["loss_geo/depth.head"]
        loss_normal_head = loss_dict["loss_geo/normal.head"]
        loss_ssim_obj = loss_dict["loss_pho/ssim.obj"]
        loss_ssim_hair = loss_dict["loss_pho/ssim.hair"]
        loss_ssim_head = loss_dict["loss_pho/ssim.head"]
        loss_mesh_laplacian = loss_dict["loss_reg/mesh.laplacian"]
        loss_mesh_normal = loss_dict["loss_reg/mesh.normal"]
        loss_mesh_edges = loss_dict["loss_reg/mesh.edges"]
        loss_mesh_vscale = loss_dict["loss_reg/mesh.vscale"]
        loss_silh_solid_hair = loss_dict["loss_reg/silh.solid_hair"]

        self.logger.info(
            "stage [%s] epoch [%.3d] step [%d/%d] global_step = %d loss = %.4f lr = %.6f\n"
            "        rgb = %.4f                     w: %.4f\n"
            "           hair = %.4f                 w: %.4f\n"
            "           head = %.4f                 w: %.4f\n"
            "           basic_head = %.4f           w: %.4f\n"
            "        silh:                                 \n"
            "           hair = %.4f                 w: %.4f\n"
            "        depth:                                \n"
            "           head = %.4f                 w: %.4f\n"
            "        normal:                               \n"
            "           head = %.4f                 w: %.4f\n"
            "        ssim = %.4f                    w: %.4f\n"
            "           hair = %.4f                 w: %.4f\n"
            "           head = %.4f                 w: %.4f\n"
            "        reg:                                  \n"
            "           mesh_laplacian = %.4f       w: %.4f\n"
            "           mesh_normal = %.4f          w: %.4f\n"
            "           mesh_edges = %.4f           w: %.4f\n"
            "           mesh_vscale = %.4f          w: %.4f\n"
            "           silh_binary = %.4f          w: %.4f\n"
            % (
                self.stage,
                epoch,
                step,
                dataset_length,
                self.global_step,
                loss.item(),
                lr,
                loss_rgb_obj.item(),
                self.get_lambda("rgb"),
                loss_rgb_hair.item(),
                self.get_lambda("rgb.hair"),
                loss_rgb_head.item(),
                self.get_lambda("rgb.head"),
                loss_rgb_basic_head.item(),
                self.get_lambda("rgb.head"),
                loss_silh_hair.item(),
                self.get_lambda("silh.hair"),
                loss_depth_head.item(),
                self.get_lambda("depth.head"),
                loss_normal_head.item(),
                self.get_lambda("normal.head"),
                loss_ssim_obj.item(),
                self.get_lambda("ssim"),
                loss_ssim_hair.item(),
                self.get_lambda("ssim"),
                loss_ssim_head.item(),
                self.get_lambda("ssim"),
                loss_mesh_laplacian.item(),
                self.get_lambda("mesh.laplacian"),
                loss_mesh_normal.item(),
                self.get_lambda("mesh.normal"),
                loss_mesh_edges.item(),
                self.get_lambda("mesh.edges"),
                loss_mesh_vscale.item(),
                self.get_lambda("mesh.verts_scale"),
                loss_silh_solid_hair.item(),
                self.get_lambda("silh.solid_hair"),
            )
        )


        if "metric/teacher_hit_rate" in loss_dict:
            hit = loss_dict["metric/teacher_hit_rate"].item()
            fb = loss_dict.get("metric/teacher_fallback_rate", torch.tensor(0.0)).item()
            miss = loss_dict.get("metric/teacher_missing_rate", torch.tensor(0.0)).item()
            self.logger.info("        teacher_hit_rate = %.4f  fallback = %.4f  missing = %.4f" % (hit, fb, miss))

        if "metric/key_l2" in loss_dict:
            key_l2 = loss_dict["metric/key_l2"].item()
            key_cos = loss_dict.get("metric/key_cos", torch.tensor(0.0)).item()
            key_ent = loss_dict.get("metric/key_entropy", torch.tensor(0.0)).item()
            self.logger.info("        key_l2 = %.4f  key_cos = %.4f  key_entropy = %.4f" % (key_l2, key_cos, key_ent))


        for key, value in self.train_losses.items():
            if key not in loss_dict:
                continue
            if self.tb_writer:
                self.tb_writer.add_scalar(key, loss_dict[key].item(), global_step)
            value.update(loss_dict[key].item())

    def run_eval(self, val_loader):
        self.logger.info("Start running evaluation on validation set:")
        self.set_eval()
        use_amp = bool(self.config.get("training.use_amp", False))
        amp_dtype_cfg = str(self.config.get("training.amp_dtype", "bf16")).lower()
        if amp_dtype_cfg in ("fp16", "float16", "half"):
            amp_dtype = torch.float16
        else:
            amp_dtype = torch.bfloat16
        use_amp = use_amp and torch.cuda.is_available()

        fast_eval_default = self.stage == "crypto"
        fast_eval = bool(self.config.get("training.eval_fast_mode", fast_eval_default))
        eval_loss_stride = int(
            self.config.get(
                "training.eval_loss_stride",
                4 if (fast_eval and self.stage == "crypto") else 1,
            )
        )
        eval_loss_stride = max(1, eval_loss_stride)
        eval_max_batches = int(self.config.get("training.eval_max_batches", 0) or 0)
        sampled_loss_batches = 0


        for val_loss_item in self.val_losses.values():
            val_loss_item.reset()

        batch_count = 0
        if fast_eval and self.stage == "crypto":
            max_batches_text = "all" if eval_max_batches <= 0 else str(eval_max_batches)
            self.logger.info(
                "    Eval fast mode: loss_stride=%d, max_batches=%s",
                eval_loss_stride,
                max_batches_text,
            )
        with torch.no_grad():
            for step, items in enumerate(val_loader):
                if eval_max_batches > 0 and batch_count >= eval_max_batches:
                    break
                batch_count += 1
                if batch_count % 20 == 0:
                    self.logger.info("    Eval progress: {}/{}".format(batch_count, len(val_loader)))

                self.set_data(items)
                with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                    outputs = self.network_forward(is_val=True)
                    need_full_loss = (
                        (not fast_eval)
                        or (self.stage != "crypto")
                        or (batch_count == 1)
                        or (batch_count % eval_loss_stride == 0)
                    )
                    if need_full_loss:
                        loss_dict = self.compute_loss(outputs)
                        sampled_loss_batches += 1
                    else:
                        loss_dict = {}

                mse, psnr, ssim_metric = self.compute_metrics(outputs)

                loss_dict["metrics/mse"] = mse
                loss_dict["metrics/psnr"] = psnr
                loss_dict["metrics/ssim"] = ssim_metric

                self.log_val(step, loss_dict)

            if fast_eval and self.stage == "crypto":
                self.logger.info(
                    "    Eval fast mode sampled full crypto losses on %d/%d batches.",
                    sampled_loss_batches,
                    batch_count,
                )


            self.logger.info("Evaluation finished, average losses: ")
            if self.stage == "crypto":

                show_keys = [
                    "loss",
                    "metrics/mse",
                    "metrics/psnr",
                    "metrics/ssim",
                    "metric/arc_sim_A_C",
                    "metric/arc_sim_A_Ahat",
                    "metric/arc_sim_A_Ahat_raw",
                    "metric/arc_sim_A_Ahat_crop_gap",
                    "metric/arc_sim_A_wrong",
                    "metric/arc_sim_C_target",
                    "metric/arc_sim_C_mid",
                    "metric/arc_sim_C_B",
                    "metric/arc_sim_C_wrong",
                    "metric/arc_sim_C_Ahat",
                    "loss_crypto/cycle",
                    "loss_crypto/target_pixel",
                    "loss_crypto/mid_id",
                    "loss_crypto/cycle_id",
                    "loss_crypto/away",
                    "loss_crypto/wrong_key",
                    "loss_crypto/wrong_id",
                    "loss_crypto/wrong_sim",
                    "loss_crypto/wrong_anchor",
                    "loss_crypto/wrong_sep",
                    "loss_crypto/wrong_to_c",
                    "loss_crypto/wrong_natural",
                    "loss_crypto/spot",
                    "loss_crypto/color_outlier",
                    "loss_crypto/patch_artifact",
                    "loss_crypto/struct_artifact",
                    "loss_crypto/anon_hard",
                    "loss_crypto/lpips",
                    "loss_crypto/style",
                    "loss_crypto/feature_pixel",
                    "loss_crypto/feature_lpips",
                    "loss_crypto/oral_luma",
                    "loss_crypto/oral_spec",
                    "loss_crypto/oral_smooth",
                    "loss_crypto/oral_darkshift",
                    "loss_crypto/id_balance",
                    "loss_crypto/skin_tone",
                    "loss_crypto/chroma_anchor",
                    "loss_crypto/dec_chroma_anchor",
                    "loss_crypto/wrong_chroma_anchor",
                    "loss_crypto/red_balance",
                    "loss_crypto/highlight",
                    "loss_crypto/dec_highlight",
                    "loss_crypto/wrong_highlight",
                    "loss_crypto/teacher_avoid",
                    "loss_crypto/tv",
                    "loss_crypto/boundary",
                    "loss_crypto/nonface_consistency",
                    "loss_crypto/grad",
                    "loss_crypto/cap_src",
                    "loss_crypto/cap_B",
                    "loss_crypto/dec_ssim",
                    "loss_crypto/dec_lpips",
                    "loss_crypto/dec_floor",
                    "loss_crypto/dec_core",
                    "loss_crypto/dec_boundary",
                    "loss_crypto/dec_range",
                    "loss_crypto/dec_from_enc",
                    "loss_crypto/dec_from_enc_id",
                    "loss_crypto/latent_cycle",
                    "loss_crypto/identity_direction",
                    "loss_crypto/visible_direction",
                    "loss_crypto/s3_dec_inv_res",
                    "loss_crypto/s3_dec_inv_grad",
                    "loss_crypto/s3_dec_inv_ring",
                    "loss_crypto/geo_enc",
                    "loss_crypto/geo_dec",
                    "loss_crypto/geo_wrong",
                    "loss_crypto/flame_delta_structure",
                    "loss_crypto/src_l1_away",
                    "loss_crypto/key_margin",
                    "loss_crypto/key_orth",
                    "loss_crypto/key_entropy",
                    "metric/key_l2",
                    "metric/key_cos",
                    "metric/key_entropy",
                    "metric/anon_boost",
                    "metric/anon_raw",
                    "metric/key_guard",
                    "metric/quality_guard",
                    "metric/recon_boost",
                    "metric/decode_safety",
                    "metric/decode_safety_gate",
                    "metric/decode_safety_recon",
                    "metric/natural_guard",
                    "metric/natural_recon_boost",
                    "metric/artifact_pressure",
                    "metric/artifact_natural_boost",
                    "metric/artifact_teacher_damp",
                    "metric/artifact_anon_damp",
                    "metric/artifact_wrong_damp",
                    "metric/wrong_guard",
                    "metric/wrong_natural_boost",
                    "metric/wrong_emergency_phase",
                    "metric/wrong_to_c_phase",
                    "metric/wrong_to_c_safe_gate",
                    "metric/ac_rebound",
                    "metric/ac_best",
                    "metric/ac_rebound_phase",
                    "metric/ac_rebound_bridge",
                    "metric/feature_cov",
                    "metric/identity_direction_cos",
                    "metric/visible_direction_cos",
                    "metric/visible_direction_mag",
                    "metric/geo_shift_enc",
                    "metric/geo_shift_wrong",
                    "metric/flame_delta_gate",
                    "metric/flame_delta_ca",
                    "metric/flame_delta_cb",
                    "metric/flame_delta_ratio",
                    "metric/flame_delta_cos",
                    "metric/src_l1_C_A",
                    "metric/nonface_l1",
                    "metric/wrong_sep_l1",
                    "metric/skin_luma_gap",
                    "metric/skin_chroma_gap",
                    "metric/skin_coverage",
                    "metric/chroma_gap",
                    "metric/chroma_luma_gap",
                    "metric/dec_chroma_gap",
                    "metric/wrong_chroma_gap",
                    "metric/color_outlier_gap",
                    "metric/patch_luma_gap",
                    "metric/patch_grad_gap",
                    "metric/struct_luma_gap",
                    "metric/struct_grad_gap",
                    "metric/struct_edge_gap",
                    "metric/wrong_to_c_l1",
                    "metric/red_rg_gap",
                    "metric/red_rb_gap",
                    "metric/highlight_peak",
                    "metric/highlight_coverage",
                    "metric/dec_highlight_peak",
                    "metric/dec_highlight_coverage",
                    "metric/wrong_highlight_peak",
                    "metric/wrong_highlight_coverage",
                    "metric/oral_luma_gap",
                    "metric/oral_spec_peak",
                    "metric/oral_artifact_pressure",
                    "metric/oral_cov",
                    "metric/s3_phase",
                    "metric/s4_phase",
                    "metric/teacher_hit_rate",
                    "metric/teacher_fallback_rate",
                    "metric/teacher_missing_rate",
                ]
                for k in show_keys:
                    v = self.val_losses.get(k, None)
                    if v is not None:
                        self.logger.info("    {}".format(v))
            else:
                for v in self.val_losses.values():
                    self.logger.info("    {}".format(v))


            if self.tb_writer:
                for key, value in self.val_losses.items():
                    self.tb_writer.add_scalar(key + "//val", value.avg, self.global_step)

        self.set_train()

    def log_val(self, step, loss_dict):
        B = self.batch_size

        for key, value in self.val_losses.items():
            if key not in loss_dict:
                continue
            v = loss_dict[key]
            if torch.is_tensor(v):
                v = v.item()
            elif isinstance(v, np.ndarray):
                v = float(np.asarray(v).mean())
            else:
                v = float(v)
            value.update(v, n=B)

    def compute_metrics(self, outputs):
        if self.stage == "crypto":
            dec_out = outputs.get("dec", None)
            if dec_out is None:
                return np.array(0.0), np.array(0.0), np.array(0.0)

            pred = dec_out.get("render_face", dec_out.get("render_fuse", None))
            if pred is None:
                return np.array(0.0), np.array(0.0), np.array(0.0)

            valid_mask = dec_out.get("raster_headmask", None)
            if valid_mask is None and "head" in self.mask:
                valid_mask = self.mask["head"]
            if valid_mask is None:
                valid_mask = torch.ones_like(pred[..., 0])

            pred_eval = pred * valid_mask[..., None] + (1.0 - valid_mask[..., None])
            gt_eval = self.img * valid_mask[..., None] + (1.0 - valid_mask[..., None])

            gt_img = (gt_eval[0]).detach().cpu().numpy() * 255.0
            pred_img = (pred_eval[0]).detach().cpu().numpy() * 255.0
            mse = float(((pred_img - gt_img) ** 2).mean())
            psnr = 10.0 * np.log10(65025.0 / max(mse, 1e-8))
            ssim_val = float(
                ssim(
                    pred_eval.permute((0, 3, 1, 2)),
                    gt_eval.permute((0, 3, 1, 2)),
                ).item()
            )
            return np.array(mse), np.array(psnr), np.array(ssim_val)

        if outputs.get("fullmask") is None:
            return np.array(0.0), np.array(0.0), np.array(0.0)


        valid_mask = outputs["fullmask"] * self.mask["full"]

        pred_eval = outputs["render_fuse"] * valid_mask[..., None] + (1.0 - valid_mask[..., None])
        gt_eval = self.img * valid_mask[..., None] + (1.0 - valid_mask[..., None])

        gt_img = (gt_eval[0]).detach().cpu().numpy() * 255
        pred_img = (pred_eval[0]).detach().cpu().numpy() * 255
        mse = ((pred_img - gt_img) ** 2).mean()
        psnr = 10 * np.log10(65025 / max(mse, 1e-8))
        ssim_val = ssim(pred_eval.permute((0, 3, 1, 2)), gt_eval.permute((0, 3, 1, 2))).item()

        return mse, psnr, ssim_val

    def visualization(self, outputs, step, label="log"):

        logdir = os.path.join(self.config["local_workspace"], label)
        directory(logdir)
        if label == "log":
            savedir = os.path.join(logdir, "it{}".format(step))
            directory(savedir)
        elif label == "eval":
            savedir = os.path.join(logdir, self.name[0])
            directory(savedir)


        if self.stage == "crypto":

            enc_out = outputs['enc']
            dec_out = outputs['dec']
            wrong_out = outputs.get('wrong', None)
            key = outputs.get('key', None)
            target_idx = outputs.get('target_idx', -1)


            use_hair_vis = bool(self.config.get("pipe.use_hair", False))
            force_fused_when_hair = bool(self.config.get("crypto.force_fused_when_hair", True))
            vis_face_only = bool(self.config.get("crypto.vis_face_only", False))
            if use_hair_vis and force_fused_when_hair:
                vis_face_only = False

            def _pick_vis_render(out):
                if vis_face_only:
                    if bool(self.config.get("crypto.vis_use_crypto_final", True)):
                        return out.get("render_crypto_final", out.get("render_face", out.get("render_fuse")))
                    return out.get("render_face", out.get("render_fuse"))


                if bool(self.config.get("crypto.vis_use_crypto_final", True)):
                    base = out.get("render_crypto_final", None)
                else:
                    base = None
                if base is None:
                    base = out.get("render_fuse_raw", None)
                if base is None:
                    base = out.get("render_fuse", out.get("render_face"))

                hair = out.get("render_hair", None)
                headmask = out.get("raster_headmask", None)
                hairmask = out.get("raster_hairmask", None)
                fullmask = out.get("fullmask", None)

                if base is not None and hair is not None and hairmask is not None:
                    try:
                        vis = base.clone()
                        hm = torch.clamp(hairmask.float(), 0.0, 1.0)
                        if hm.dim() == 3:
                            hm = hm.unsqueeze(-1)
                        if hm.shape[-1] == 1:
                            hm = hm.expand(-1, -1, -1, 3)
                        vis = hm * hair + (1.0 - hm) * vis


                        if fullmask is not None:
                            fm = torch.clamp(fullmask.float(), 0.0, 1.0)
                            if fm.dim() == 3:
                                fm = fm.unsqueeze(-1)
                            if fm.shape[-1] == 1:
                                fm = fm.expand(-1, -1, -1, 3)
                            vis = fm * vis + (1.0 - fm) * base
                        return vis
                    except Exception:
                        pass


                return base

            render_enc_t = _pick_vis_render(enc_out)
            render_dec_t = _pick_vis_render(dec_out)
            render_enc = render_enc_t[0].detach().cpu().numpy()
            render_dec = render_dec_t[0].detach().cpu().numpy()


            vis_gt_full = bool(self.config.get("crypto.vis_gt_full", not vis_face_only))
            if vis_gt_full:
                gt_head = self.img[0].detach().cpu().numpy()
            else:
                if "gt_head" in self.buffer:
                    gt_head = self.buffer["gt_head"][0].detach().cpu().numpy()
                else:
                    gt_head = self.img[0].detach().cpu().numpy()


            vis_fill_nonface_from_gt_when_nohair = bool(
                self.config.get("crypto.vis_fill_nonface_from_gt_when_nohair", True)
            )

            def _vis_fill_nonface(out, pred_np, gt_np):

                if out.get("render_hair", None) is not None:
                    return pred_np
                if use_hair_vis or (not vis_fill_nonface_from_gt_when_nohair):
                    return pred_np
                use_render_mask = bool(self.config.get("crypto.vis_nohair_use_render_mask", True))
                m = out.get("raster_headmask", None) if use_render_mask else None
                if m is None:
                    m = self.mask.get("head", None)
                if m is None:
                    return pred_np


                try:
                    if bool(self.config.get("crypto.vis_nohair_use_focus_mask", True)):
                        m_focus = self._focus_crypto_mask(m)
                        if m_focus is not None:
                            m = m_focus
                    erode_k = int(self.config.get("crypto.vis_nohair_face_erode_k", 5))
                    m = self._erode_mask(m, erode_k)
                    blur_k = int(self.config.get("crypto.vis_nohair_face_blur_k", 0))
                    if blur_k > 1:
                        m = self._avg_blur_mask(m, blur_k)
                except Exception:
                    pass
                m_np = m[0].detach().cpu().numpy()
                if m_np.ndim == 2:
                    m_np = m_np[..., None]
                m_np = np.clip(m_np, 0.0, 1.0)
                if m_np.shape[-1] == 1:
                    m_np = np.repeat(m_np, 3, axis=-1)
                return m_np * pred_np + (1.0 - m_np) * gt_np

            render_enc = _vis_fill_nonface(enc_out, render_enc, gt_head)
            render_dec = _vis_fill_nonface(dec_out, render_dec, gt_head)


            if wrong_out is not None:
                render_wrong_t = _pick_vis_render(wrong_out)
                render_wrong = render_wrong_t[0].detach().cpu().numpy()
                render_wrong = _vis_fill_nonface(wrong_out, render_wrong, gt_head)
            else:
                render_wrong = np.ones_like(render_dec)


            savepath = os.path.join(savedir, "encrypt_C_it{}.png".format(step))
            cv2.imwrite(savepath, np.clip(render_enc, 0, 1) * 255)

            savepath = os.path.join(savedir, "decrypt_Ahat_it{}.png".format(step))
            cv2.imwrite(savepath, np.clip(render_dec, 0, 1) * 255)

            savepath = os.path.join(savedir, "gt_A_it{}.png".format(step))
            cv2.imwrite(savepath, np.clip(gt_head, 0, 1) * 255)

            savepath = os.path.join(savedir, "decrypt_wrong_it{}.png".format(step))
            cv2.imwrite(savepath, np.clip(render_wrong, 0, 1) * 255)


            top = np.concatenate([gt_head, render_enc], axis=1)
            bottom = np.concatenate([render_dec, render_wrong], axis=1)
            grid = np.concatenate([top, bottom], axis=0)
            savepath = os.path.join(savedir, "grid_it{}.png".format(step))
            cv2.imwrite(savepath, np.clip(grid, 0, 1) * 255)


            if key is not None and self.config.get("crypto.export_key", False):
                key_dir = self.config.get("crypto.export_key_dir", os.path.join(self.config["local_workspace"], "keys"))
                directory(key_dir)
                mode = self.config.get("crypto.export_key_mode", "once")
                if not hasattr(self, "_key_exported"):
                    self._key_exported = False

                should_export = (mode == "per_iter") or (mode == "once" and not self._key_exported)
                if should_export:
                    key_cpu = key.detach().cpu()
                    key_path = os.path.join(key_dir, f"key_it{step}.pt" if mode == "per_iter" else "key.pt")
                    torch.save({"key": key_cpu[0:1], "step": step, "target_idx": int(target_idx)}, key_path)

                    meta = {
                        "step": int(step),
                        "target_idx": int(target_idx),
                        "use_content_key": bool(self.config.get("crypto.use_content_key", False)),
                        "mid_B_path": self.config.get("crypto.mid_B_path", None),
                        "mid_alpha": float(self.config.get("crypto.mid_alpha", 0.5)),
                    }
                    meta_path = os.path.join(key_dir, f"key_it{step}_meta.json" if mode == "per_iter" else "key_meta.json")
                    with open(meta_path, "w") as f:
                        import json
                        json.dump(meta, f, indent=2)
                    self._key_exported = True

            return {
                "render_enc": render_enc,
                "render_dec": render_dec
            }

        valid_mask = self.mask["full"]
        hair_mask = self.mask["hair"]
        face_mask = self.mask["head"]
        valid_mask, face_mask, hair_mask = valid_mask.bool(), face_mask.bool(), hair_mask.bool()


        savepath = os.path.join(savedir, "gt_it{}.png".format(step))
        gt_img = self.img[0].detach().cpu().numpy()
        cv2.imwrite(savepath, gt_img * 255)


        savepath = os.path.join(savedir, "rendering_it{}.png".format(step))
        render_fuse = outputs["render_fuse"][0].detach().cpu().numpy()
        cv2.imwrite(savepath, render_fuse * 255)

        face_visuals = self.facewrapper.visualize(savedir, outputs, step)
        hair_visuals = self.hairwrapper.visualize(savedir, outputs, step)
        gt_head, gt_head_normal, render_head, raster_headmask, head_normal, head_geomap, colored_mask = (
            face_visuals["gt_head"],
            face_visuals["gt_head_normal"],
            face_visuals["render_head"],
            face_visuals["raster_headmask"],
            face_visuals["head_normal"],
            face_visuals["head_geomap"],
            face_visuals["colored_mask"],
        )
        gt_hair, raster_hairmask, render_hair = (
            hair_visuals["gt_hair"],
            hair_visuals["raster_hairmask"],
            hair_visuals["render_hair"],
        )


        white_img = np.ones((self.img_h, self.img_w, 3))

        savepath = os.path.join(savedir, "combined_it{}.png".format(step))
        gt = np.concatenate([gt_img, gt_head, gt_head_normal[..., ::-1], gt_hair], axis=1)

        alpha = 0.4
        color = [1.0, 0.0, 0.0]
        head_withmask = cv2.addWeighted(render_head, 1.0, color_mask(raster_hairmask, color=color), alpha, 0)
        hair_withmask = cv2.addWeighted(render_hair, 1.0, color_mask(raster_headmask, color=color), alpha, 0)
        pred = np.concatenate([render_fuse, head_withmask, head_normal[..., ::-1], hair_withmask], axis=1)

        alpha = 0.5
        color_pred = [0.0, 0.0, 0.8]
        color_gt = [0.0, 0.6, 0.3]
        headmask_gt = face_mask[0, ..., None].detach().cpu().numpy().repeat(3, axis=-1)
        hairmask_gt = hair_mask[0, ..., None].detach().cpu().numpy().repeat(3, axis=-1)
        headmask_withgt = cv2.addWeighted(
            color_mask(raster_headmask, color=color_pred, bg_white=True),
            1.0,
            color_mask(headmask_gt, color=color_gt),
            alpha,
            0,
        )
        hairmask_withgt = cv2.addWeighted(
            color_mask(raster_hairmask, color=color_pred, bg_white=True),
            1.0,
            color_mask(hairmask_gt, color=color_gt),
            alpha,
            0,
        )
        mask = np.concatenate([head_geomap, headmask_withgt, colored_mask, hairmask_withgt], axis=1)
        combined_img = np.concatenate([gt, pred, mask], axis=0)
        cv2.imwrite(savepath, combined_img * 255)

        self.facewrapper.visualize_textures(savedir, step)

        if outputs["fullmask"] is not None:
            savepath = os.path.join(savedir, "fullmask_it{}.png".format(step))
            fullmask = outputs["fullmask"] * self.mask["full"]
            cv2.imwrite(savepath, fullmask[0].detach().cpu().numpy() * 255)


        if label == "eval":
            savepath = os.path.join(savedir, "metrics.txt")
            mse, psnr, ssim_metric = self.compute_metrics(outputs)

            with open(savepath, "w") as f:
                f.write("MSE: {}\n".format(mse))
                f.write("PSNR: {}\n".format(psnr))
                f.write("SSIM: {}\n".format(ssim_metric))

            print("MSE: {}\nPSNR: {}\nSSIM: {}\n".format(mse, psnr, ssim_metric))

    def clip_grad(self, max_norm=0.01):
        for dict in self.parameters_to_train:
            torch.nn.utils.clip_grad_norm_(dict["params"], max_norm)

    def save_ckpt(self, filename):
        """Save checkpoint"""

        if self.stage == "crypto":
            key_path = filename.replace(".pth", "_key.pt")

            torch.save(self.keynet.state_dict(), key_path)

        save_dict = {
            "global_step": self.global_step,
            "epoch": self.current_epoch,
            "stage": self.stage,
            "stage_step": self.stage_step,
            "optimizer": self.optimizer.state_dict(),
        }

        save_dict.update(self.facewrapper.state_dict())
        save_dict.update(self.hairwrapper.state_dict())

        torch.save(save_dict, filename)

        basedir = os.path.dirname(filename)
        npz_path = os.path.join(basedir, "flame_params.npz")
        flame_params = {k: v.detach().cpu().numpy() for k, v in self.all_flame_params.items()}
        np.savez(npz_path, **flame_params)

    def nan_debug(self, loss):

        if not self.nan_detect and loss.isnan().any():
            self.nan_detect = True
            checkpoint_path = os.path.join(self.config["local_workspace"], "nan_break.pth")
            self.save_ckpt(checkpoint_path)
            print("NaN break checkpoint has saved at {}".format(checkpoint_path))
            print("Data {}".format(self.name))
            return False

    def train_epoch(self, train_loader, val_loader, show_time=False, max_steps=0):

        self.set_train()
        use_amp = bool(self.config.get("training.use_amp", False))
        amp_dtype_cfg = str(self.config.get("training.amp_dtype", "bf16")).lower()
        if amp_dtype_cfg in ("fp16", "float16", "half"):
            amp_dtype = torch.float16
        else:
            amp_dtype = torch.bfloat16
        use_amp = use_amp and torch.cuda.is_available()
        use_fp16_scaler = use_amp and (amp_dtype == torch.float16)
        if use_fp16_scaler and (not hasattr(self, "_amp_scaler")):
            self._amp_scaler = torch.cuda.amp.GradScaler(enabled=True)

        warmup_steps = 10
        ld_timer = CUDA_Timer("load data", self.logger, valid=show_time, warmup_steps=warmup_steps)
        sd_timer = CUDA_Timer("set data", self.logger, valid=show_time, warmup_steps=warmup_steps)
        f_timer = CUDA_Timer("forward", self.logger, valid=show_time, warmup_steps=warmup_steps)
        cl_timer = CUDA_Timer("compute loss", self.logger, valid=show_time, warmup_steps=warmup_steps)
        b_timer = CUDA_Timer("backward", self.logger, valid=show_time, warmup_steps=warmup_steps)
        pp_timer = CUDA_Timer("post process", self.logger, valid=show_time, warmup_steps=warmup_steps)
        up_timer = CUDA_Timer("update params", self.logger, valid=show_time, warmup_steps=warmup_steps)
        ld_timer.start(0)

        for step, items in enumerate(train_loader):
            if max_steps > 0 and self.global_step >= max_steps:
                break

            step += 1
            self.global_step += 1
            self.stage_step += 1

            if show_time and self.global_step > warmup_steps:
                ld_timer.end(step - 1)

            if self.stage in ["joint"]:
                self.hairwrapper.update_xyz_lr(self.stage_step, self.optimizer)
            self._update_crypto_micro_unfreeze()


            sd_timer.start(step)
            self.set_data(items)
            sd_timer.end(step)


            f_timer.start(step)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                outputs = self.network_forward()
            f_timer.end(step)


            cl_timer.start(step)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                loss_dict = self.compute_loss(outputs)
            cl_timer.end(step)
            loss = loss_dict["loss"]

            self.nan_debug(loss)


            b_timer.start(step)
            if use_fp16_scaler:
                self._amp_scaler.scale(loss).backward()
            else:
                loss.backward()
            b_timer.end(step)


            up_timer.start(step)

            if use_fp16_scaler:
                self._amp_scaler.step(self.optimizer)
                self._amp_scaler.update()
            else:
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            up_timer.end(step)


            if step > 0 and (step % 10 == 0 or step == len(train_loader)):
                self.log_training(
                    self.current_epoch,
                    step,
                    self.global_step,
                    len(train_loader),
                    loss_dict,
                )


            if self.stage_step == 1 or self.global_step % self.config["training.visual_interval"] == 0:
                self.visualization(self._detach_tree(outputs), self.global_step)

            if self.global_step % 2000 == 0:

                checkpoint_path = os.path.join(self.config["local_workspace"], "checkpoint_latest.pth")
                if os.path.exists(checkpoint_path):
                    os.remove(checkpoint_path)
                self.save_ckpt(checkpoint_path)
                self.logger.info("Latest checkpoint saved at {}".format(checkpoint_path))

            if self.global_step % 5000 == 0:

                obj_path = os.path.join(
                    self.config["local_workspace"], "mesh_with_offsets_it{}.obj".format(self.global_step)
                )
                self.facewrapper.save_mesh(obj_path)

            if self.global_step > 0 and self.global_step % self.config["training.eval_interval"] == 0:

                del outputs, loss_dict, loss
                torch.cuda.empty_cache()
                self.run_eval(val_loader)


                checkpoint_path = os.path.join(
                    self.config["local_workspace"],
                    "checkpoint_%012d.pth" % self.global_step,
                )
                self.save_ckpt(checkpoint_path)

            if show_time and self.global_step > warmup_steps:
                ld_timer.start(step)


        return True


