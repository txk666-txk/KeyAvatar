import argparse
import csv
import json
import logging
import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from lpips import LPIPS
except Exception:
    LPIPS = None


sys.path.append(os.getcwd())

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", required=True, help="Path to config file")
    parser.add_argument("--workspace", required=True, help="Workspace path")
    parser.add_argument("--version", required=True, help="Experiment version")
    parser.add_argument("--source_id", default=None, help="Source identity id, e.g. 074.")
    parser.add_argument("--target_id", default=None, help="Surrogate/target identity id, e.g. 218.")
    parser.add_argument("--checkpoint", default="checkpoint_latest.pth", help="Checkpoint filename or absolute path")
    parser.add_argument("--eval_tag", default="eval_results", help="Subdirectory name under the workspace for outputs")
    parser.add_argument("--batch_size", type=int, default=1, help="Evaluation batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument(
        "--metric_device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for LPIPS/FaceNet metrics. Keep cpu if CUDA conv engine is unstable.",
    )
    parser.add_argument(
        "--id_nets",
        "--id-nets",
        default="facenet_vggface2",
        help=(
            "Comma-separated identity evaluators: facenet_vggface2,facenet_casia,"
            "arcface_insightface,adaface_ir50. Unsupported names are skipped."
        ),
    )
    parser.add_argument(
        "--arcface_onnx_path",
        "--arcface-onnx-path",
        default="",
        help="Optional path to InsightFace ArcFace ONNX, e.g. w600k_r50.onnx.",
    )
    parser.add_argument(
        "--adaface_model_path",
        "--adaface-model-path",
        default="",
        help="Optional path to AdaFace IR50 PyTorch state_dict, e.g. models/adaface/.../model.pt.",
    )
    parser.add_argument("--wrong_key_strategy", default=None, help="Override crypto.wrong_key_strategy for evaluation")
    parser.add_argument("--near_key_eps", type=float, default=None, help="Near-key perturbation epsilon for near_perturb")
    parser.add_argument(
        "--eval_seed",
        type=int,
        default=-1,
        help="Optional deterministic seed for unmatched-key/near-key sampling during evaluation.",
    )
    parser.add_argument("--fast_dev_run", action="store_true", help="Run only a few steps for debugging")
    return parser.parse_args()


def seed_eval(seed: int) -> None:
    if seed < 0:
        return
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_psnr(img1, img2):

    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100.0
    return 20 * np.log10(1.0 / np.sqrt(mse))


def compute_ssim(img1, img2):

    x = img1.astype(np.float64)
    y = img2.astype(np.float64)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ux = x.mean()
    uy = y.mean()
    vx = ((x - ux) ** 2).mean()
    vy = ((y - uy) ** 2).mean()
    cov = ((x - ux) * (y - uy)).mean()
    return float(((2 * ux * uy + c1) * (2 * cov + c2)) / ((ux ** 2 + uy ** 2 + c1) * (vx + vy + c2) + 1e-12))


def central_face_mask(height, width):
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.56
    rx = max(width * 0.34, 1.0)
    ry = max(height * 0.43, 1.0)
    mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
    return mask.astype(np.float32)


def masked_mean_abs(x, mask):
    if x.ndim == 3:
        m = mask[..., None]
    else:
        m = mask
    den = np.maximum(m.sum(), 1e-6)
    return float((np.abs(x) * m).sum() / den)


def low_high_metrics(img_a, img_b, mask):
    low_a = cv2.GaussianBlur(img_a, (31, 31), 0)
    low_b = cv2.GaussianBlur(img_b, (31, 31), 0)
    high_a = img_a - low_a
    high_b = img_b - low_b
    low_delta = masked_mean_abs(low_b - low_a, mask)
    high_delta = masked_mean_abs(high_b - high_a, mask)
    return {
        "lowfreq_delta": low_delta,
        "highfreq_delta": high_delta,
        "low_high_ratio": low_delta / max(high_delta, 1e-6),
        "artifact_proxy": high_delta / max(low_delta, 1e-6),
    }


def region_lowfreq_delta(img_a, img_b, mask):
    low_a = cv2.GaussianBlur(img_a, (31, 31), 0)
    low_b = cv2.GaussianBlur(img_b, (31, 31), 0)
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = xx / max(float(w - 1), 1.0)
    y = yy / max(float(h - 1), 1.0)
    regions = []
    for cx, cy, sx, sy in [
        (0.50, 0.56, 0.13, 0.16),
        (0.50, 0.72, 0.20, 0.11),
        (0.32, 0.60, 0.16, 0.18),
        (0.68, 0.60, 0.16, 0.18),
        (0.50, 0.58, 0.32, 0.34),
    ]:
        r = np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2)).astype(np.float32)
        regions.append(r * mask)
    union = np.maximum.reduce(regions)
    return masked_mean_abs(low_b - low_a, union)


def heatmap(delta):
    d = np.abs(delta).mean(axis=2)
    d = d / max(float(np.percentile(d, 99.0)), 1e-6)
    d = np.clip(d * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(d, cv2.COLORMAP_INFERNO)


def update_metric(sums, counts, key, value):
    if value is None:
        return
    try:
        v = float(value)
    except Exception:
        return
    if np.isnan(v) or np.isinf(v):
        return
    sums[key] = sums.get(key, 0.0) + v
    counts[key] = counts.get(key, 0) + 1


def to_bchw(img):

    if img.ndim != 4:
        raise ValueError(f"Expected 4D tensor, got shape {tuple(img.shape)}")
    if img.shape[-1] == 3:
        return img.permute(0, 3, 1, 2).contiguous()
    if img.shape[1] == 3:
        return img
    raise ValueError(f"Cannot infer channel dim from shape {tuple(img.shape)}")


def to_hwc_numpy(img):

    t = img[0].detach().float().cpu()
    if t.ndim != 3:
        raise ValueError(f"Expected 3D tensor after batch squeeze, got {tuple(t.shape)}")
    if t.shape[0] == 3:
        t = t.permute(1, 2, 0)
    arr = t.numpy()
    return np.clip(arr, 0.0, 1.0)


def build_logger():
    logger = logging.getLogger("MeGAEvalCrypto")
    stream_handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter("[%(asctime)s %(filename)s] %(message)s")
    stream_handler.setFormatter(formatter)
    logger.handlers = [stream_handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def parse_id_net_names(spec):
    names = []
    for raw in str(spec or "").replace(";", ",").split(","):
        name = raw.strip().lower().replace("-", "_")
        if not name:
            continue
        if name in {"facenet", "vggface2"}:
            name = "facenet_vggface2"
        if name in {"casia", "casia_webface"}:
            name = "facenet_casia"
        if name in {"arcface", "insightface", "insightface_arcface", "arcface_r50", "w600k_r50"}:
            name = "arcface_insightface"
        if name in {"adaface", "adaface_ir50", "adaface_ir50_ms1mv2", "cvlface_adaface_ir50_ms1mv2"}:
            name = "adaface_ir50"
        if name not in names:
            names.append(name)
    return names or ["facenet_vggface2"]


def project_root():
    return os.path.dirname(os.path.abspath(__file__))


def legacy_project_root():
    value = os.environ.get("KEYAVATAR_LEGACY_ROOT", "").strip()
    return value or None


def model_root():
    return os.environ.get("KEYAVATAR_MODEL_ROOT", os.path.join(project_root(), "models"))


def data_root(config=None):
    config = config or {}
    value = os.environ.get("KEYAVATAR_DATA_ROOT") or config.get("path.data_root") or project_root()
    if value in {"${KEYAVATAR_DATA_ROOT}", "__DATA_ROOT__"}:
        value = project_root()
    return value


def normalize_subject_id(value):
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    return f"{int(value):03d}" if value.isdigit() else value


def target_views_template(tid):
    return [
        {"image_path": f"${{KEYAVATAR_ROOT}}/targets/{tid}/view_{idx:03d}.png", "target_id": tid}
        for idx in range(5)
    ]


def apply_pair_config(config, source_id=None, target_id=None):
    sid = normalize_subject_id(source_id or os.environ.get("KEYAVATAR_SOURCE_ID") or config.get("pair.source_id"))
    tid = normalize_subject_id(target_id or os.environ.get("KEYAVATAR_TARGET_ID") or config.get("pair.target_id"))
    if not sid and not tid:
        return config
    if not sid or not tid:
        raise ValueError("Both source and target identity ids must be provided.")
    if sid == tid:
        raise ValueError(f"Source and target identities must differ, got {sid}.")

    pair = f"{sid}_to_{tid}"
    config["pair.source_id"] = sid
    config["pair.target_id"] = tid
    config["pair.name"] = pair
    config["data.root"] = (
        f"${{KEYAVATAR_DATA_ROOT}}/nersemble/{sid}/"
        f"UNION10_{sid}_EMO1234EXP234589_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine"
    )
    config["data.canonical_flame_path"] = (
        f"${{KEYAVATAR_DATA_ROOT}}/nersemble/{sid}/"
        f"{sid}_EMO-1_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine/"
        "flame_param/00000.npz"
    )
    config["training.pretrained_checkpoint_path"] = (
        f"${{KEYAVATAR_DATA_ROOT}}/mega_output/{sid}/train_{sid}_b16_MeGA/checkpoint_latest.pth"
    )
    config["crypto.target_ckpt_path"] = (
        f"${{KEYAVATAR_DATA_ROOT}}/mega_output/{tid}/train_{tid}_b16_MeGA/checkpoint_latest.pth"
    )
    config["crypto.target_flame_params_path"] = (
        f"${{KEYAVATAR_DATA_ROOT}}/mega_output/{tid}/train_{tid}_b16_MeGA/flame_params.npz"
    )
    config["crypto.teacher_dir"] = f"${{KEYAVATAR_DATA_ROOT}}/teacher_seq/{pair}/renders"
    config["crypto.targets"] = target_views_template(tid)
    config["crypto.mid_B_path"] = f"${{KEYAVATAR_ROOT}}/targets/{tid}/view_002.png"
    config["local_workspace"] = f"${{KEYAVATAR_DATA_ROOT}}/workspace/keyavatar_{pair}"
    config["log_file"] = f"${{KEYAVATAR_DATA_ROOT}}/workspace/keyavatar_{pair}/training.log"
    config["training.epochs"] = 3 if sid == "218" else 2
    if sid in {"264", "302", "460"}:
        config["path.project_root"] = "${KEYAVATAR_ROOT}"
        config["path.data_root"] = "${KEYAVATAR_DATA_ROOT}"
        config["gs.init_pts"] = f"${{KEYAVATAR_DATA_ROOT}}/nersemble/{sid}/init_pts_150000.npy"
        config["gs.pretrain"] = "${KEYAVATAR_DATA_ROOT}/mega_output/306/train_306_b8_MeGA_hair/checkpoint_latest.pth"
    else:
        config.pop("path.project_root", None)
        config.pop("path.data_root", None)
        config["gs.init_pts"] = None
        config["gs.pretrain"] = None
    return config


def resolve_datatype(config_path, config):
    if config.get("datatype") == "nersemble":
        return "nersemble"
    parts = os.path.normpath(config_path).split(os.sep)
    if "nersemble" in parts:
        return "nersemble"
    if "nersemble" in str(config.get("data.root", "")).lower():
        return "nersemble"
    return "nersemble"


def rewrite_path_value(value, config):
    if not isinstance(value, str):
        return value

    root = project_root()
    data = data_root(config)
    model = model_root()
    legacy_root = config.get("path.legacy_project_root") or legacy_project_root()
    replacements = {
        "${KEYAVATAR_ROOT}": root,
        "__KEYAVATAR_ROOT__": root,
        "${KEYAVATAR_DATA_ROOT}": data,
        "__DATA_ROOT__": data,
        "${KEYAVATAR_MODEL_ROOT}": model,
        "__MODEL_ROOT__": model,
        "${KEYAVATAR_SOURCE_ID}": str(config.get("pair.source_id", "")),
        "__SOURCE_ID__": str(config.get("pair.source_id", "")),
        "${KEYAVATAR_TARGET_ID}": str(config.get("pair.target_id", "")),
        "__TARGET_ID__": str(config.get("pair.target_id", "")),
        "${KEYAVATAR_PAIR}": str(config.get("pair.name", "")),
        "__PAIR__": str(config.get("pair.name", "")),
    }
    for token, repl in replacements.items():
        if token in value:
            value = value.replace(token, repl)

    if isinstance(legacy_root, str) and legacy_root and value.startswith(legacy_root + os.sep) and not os.path.exists(value):
        rel = os.path.relpath(value, legacy_root)
        candidates = [os.path.join(data, rel), os.path.join(root, rel)]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        if config.get("path.rewrite_missing_legacy_paths", True):
            return candidates[0]
    return value


def rewrite_paths(obj, config):
    if isinstance(obj, dict):
        return {k: rewrite_paths(v, config) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rewrite_paths(v, config) for v in obj]
    return rewrite_path_value(obj, config)


def local_facenet_weight(pretrained):
    filename_map = {
        "vggface2": "20180402-114759-vggface2.pt",
        "casia-webface": "20180408-102900-casia-webface.pt",
    }
    filename = filename_map.get(pretrained)
    if filename is None:
        return None
    candidates = [
        os.path.join(model_root(), "facenet_pytorch", filename),
        os.path.join(project_root(), "models", "facenet_pytorch", filename),
    ]
    legacy_root = legacy_project_root()
    if legacy_root:
        candidates.append(os.path.join(legacy_root, "models", "facenet_pytorch", filename))
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def load_facenet_identity_model(pretrained, metric_device, logger):
    from facenet_pytorch import InceptionResnetV1

    local_path = local_facenet_weight(pretrained)
    if local_path:
        num_classes = 8631 if pretrained == "vggface2" else 10575
        model = InceptionResnetV1(pretrained=None, classify=False)
        model.logits = torch.nn.Linear(512, num_classes)
        state_dict = torch.load(local_path, map_location="cpu")
        model.load_state_dict(state_dict)
        logger.info(f"Loaded FaceNet {pretrained} from local repo model: {local_path}")
        return model.eval().to(metric_device)

    logger.info(f"Local FaceNet {pretrained} weight not found; using facenet_pytorch default loader.")
    return InceptionResnetV1(pretrained=pretrained, classify=False).eval().to(metric_device)


class InsightFaceArcFaceONNX:
    """Minimal ONNX Runtime wrapper for InsightFace ArcFace recognition models."""

    def __init__(self, onnx_path, logger):
        import onnxruntime as ort

        self.onnx_path = onnx_path
        self.session = ort.InferenceSession(
            onnx_path,
            providers=["CPUExecutionProvider"],
        )
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        self.output_name = self.session.get_outputs()[0].name
        logger.info(f"Loaded InsightFace ArcFace ONNX: {onnx_path}")

    def __call__(self, img_bchw):
        x = img_bchw.detach().float().cpu()
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected BCHW RGB/BGR tensor, got {tuple(x.shape)}")
        x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)
        x = (x - 0.5) / 0.5
        arr = x.numpy().astype(np.float32)
        out = self.session.run([self.output_name], {self.input_name: arr})[0]
        emb = torch.from_numpy(out).float()
        return F.normalize(emb, dim=-1)


class AdaFaceIRBlock(nn.Module):
    """Residual IR block matching the CVLFace AdaFace IR50 state_dict layout."""

    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        if in_channels == out_channels:
            self.shortcut_layer = nn.MaxPool2d(kernel_size=1, stride=stride)
        else:
            self.shortcut_layer = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(out_channels),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return self.res_layer(x) + self.shortcut_layer(x)


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class AdaFaceIR50Backbone(nn.Module):
    """IR-50 face-recognition backbone used by AdaFace CVLFace checkpoints."""

    def __init__(self):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
        )
        channels = [64] * 3 + [128] * 4 + [256] * 14 + [512] * 3
        strides = [2, 1, 1, 2, 1, 1, 1, 2] + [1] * 13 + [2, 1, 1]
        blocks = []
        in_channels = 64
        for out_channels, stride in zip(channels, strides):
            blocks.append(AdaFaceIRBlock(in_channels, out_channels, stride))
            in_channels = out_channels
        self.body = nn.Sequential(*blocks)
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Dropout(p=0.4),
            Flatten(),
            nn.Linear(512 * 7 * 7, 512),
            nn.BatchNorm1d(512, affine=False),
        )

    def forward(self, x):
        x = self.input_layer(x)
        x = self.body(x)
        x = self.output_layer(x)
        return x


class AdaFaceIR50Evaluator(nn.Module):
    """Local AdaFace IR50 evaluator loaded from repo-local CVLFace weights."""

    def __init__(self, model_path, metric_device, logger):
        super().__init__()
        self.net = AdaFaceIR50Backbone()
        state_dict = torch.load(model_path, map_location="cpu")
        if not isinstance(state_dict, dict):
            raise TypeError(f"AdaFace checkpoint must be a state_dict, got {type(state_dict)}")
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        unexpected = [k for k in unexpected if k]
        missing = [k for k in missing if k]
        if missing or unexpected:
            raise RuntimeError(
                f"AdaFace state_dict mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}"
            )
        self.eval().to(metric_device)
        logger.info(f"Loaded AdaFace IR50 evaluator: {model_path}")

    def forward(self, img_bchw):
        x = img_bchw.detach().float()
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected BCHW RGB tensor, got {tuple(x.shape)}")
        x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)
        x = (x - 0.5) / 0.5
        emb = self.net(x)
        return F.normalize(emb, dim=-1)


def default_arcface_onnx_candidates():
    candidates = [
        os.path.join(model_root(), "insightface", "buffalo_l", "w600k_r50.onnx"),
        os.path.join(project_root(), "models", "insightface", "buffalo_l", "w600k_r50.onnx"),
        os.path.join(os.getcwd(), "models", "insightface", "buffalo_l", "w600k_r50.onnx"),
        os.path.expanduser("~/.insightface/models/buffalo_l/w600k_r50.onnx"),
        os.path.expanduser("~/.insightface/models/antelopev2/glintr100.onnx"),
        os.path.expanduser("~/.insightface/models/antelopev2/w600k_r50.onnx"),
        os.path.join(os.getcwd(), "weights", "w600k_r50.onnx"),
        os.path.join(os.getcwd(), "pretrained", "w600k_r50.onnx"),
        os.path.join(os.getcwd(), "eval", "w600k_r50.onnx"),
    ]
    legacy_root = legacy_project_root()
    if legacy_root:
        candidates.append(os.path.join(legacy_root, "models", "insightface", "buffalo_l", "w600k_r50.onnx"))
    return candidates


def resolve_arcface_onnx_path(user_path):
    if user_path:
        path = os.path.expanduser(user_path)
        return path if os.path.exists(path) else None
    for path in default_arcface_onnx_candidates():
        if os.path.exists(path):
            return path
    return None


def default_adaface_model_candidates():
    return [
        os.path.join(
            project_root(),
            "models",
            "adaface",
            "cvlface_adaface_ir50_ms1mv2",
            "pretrained_model",
            "model.pt",
        ),
        os.path.join(
            project_root(),
            "models",
            "adaface",
            "cvlface_adaface_ir50_ms1mv2",
            "model.pt",
        ),
        os.path.join(os.getcwd(), "models", "adaface", "pretrained_model", "model.pt"),
        os.path.join(os.getcwd(), "weights", "adaface_ir50_ms1mv2.pt"),
    ]


def resolve_adaface_model_path(user_path):
    if user_path:
        path = os.path.expanduser(user_path)
        return path if os.path.exists(path) else None
    for path in default_adaface_model_candidates():
        if os.path.exists(path):
            return path
    return None


def load_identity_models(names, metric_device, logger, arcface_onnx_path="", adaface_model_path=""):
    models = {}
    facenet_map = {
        "facenet_vggface2": "vggface2",
        "facenet_casia": "casia-webface",
    }
    for name in names:
        if name in facenet_map:
            try:
                from facenet_pytorch import InceptionResnetV1
            except Exception as e:
                logger.warning(f"facenet_pytorch unavailable, skip '{name}': {e}")
                continue
            pretrained = facenet_map[name]
            try:
                logger.info(f"Loading identity evaluator: {name} ({pretrained})")
                models[name] = load_facenet_identity_model(pretrained, metric_device, logger)
            except Exception as e:
                logger.warning(f"Identity evaluator '{name}' unavailable; skip: {e}")
            continue
        if name == "arcface_insightface":
            onnx_path = resolve_arcface_onnx_path(arcface_onnx_path)
            if onnx_path is None:
                logger.warning(
                    "Identity evaluator 'arcface_insightface' unavailable; "
                    "provide --arcface_onnx_path /path/to/w600k_r50.onnx. "
                    "The local buffalo_l.zip is not used unless it is extracted."
                )
                continue
            try:
                models[name] = InsightFaceArcFaceONNX(onnx_path, logger)
            except Exception as e:
                logger.warning(f"Identity evaluator 'arcface_insightface' unavailable; skip: {e}")
            continue
        if name == "adaface_ir50":
            model_path = resolve_adaface_model_path(adaface_model_path)
            if model_path is None:
                logger.warning(
                    "Identity evaluator 'adaface_ir50' unavailable; "
                    "provide --adaface_model_path /path/to/model.pt."
                )
                continue
            try:
                models[name] = AdaFaceIR50Evaluator(model_path, metric_device, logger)
            except Exception as e:
                logger.warning(f"Identity evaluator 'adaface_ir50' unavailable; skip: {e}")
            continue
        else:
            logger.warning(f"Identity evaluator '{name}' is not implemented; skip.")
            continue
    return models


def compute_identity_sims(models, metric_device, img_a, img_c, img_ahat, img_wrong):
    sims = {}
    if not models:
        return sims
    tensors = {
        "A": img_a,
        "C": img_c,
        "Ahat": img_ahat,
    }
    if img_wrong is not None:
        tensors["wrong"] = img_wrong
    with torch.no_grad():
        for name, model in models.items():
            try:
                emb = {}
                for key, img in tensors.items():
                    emb[key] = model(F.interpolate(img.to(metric_device), size=(160, 160), mode="bilinear"))
                sims[f"id_{name}_A_C"] = F.cosine_similarity(emb["A"], emb["C"]).mean().item()
                sims[f"id_{name}_A_Ahat"] = F.cosine_similarity(emb["A"], emb["Ahat"]).mean().item()
                if "wrong" in emb:
                    sims[f"id_{name}_A_wrong"] = F.cosine_similarity(emb["A"], emb["wrong"]).mean().item()
                else:
                    sims[f"id_{name}_A_wrong"] = float("nan")
            except Exception:
                sims[f"id_{name}_A_C"] = float("nan")
                sims[f"id_{name}_A_Ahat"] = float("nan")
                sims[f"id_{name}_A_wrong"] = float("nan")
    return sims


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by JointTrainer, but CUDA is not available.")
    seed_eval(int(args.eval_seed))

    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f)
    config = apply_pair_config(config, args.source_id, args.target_id)
    config.setdefault("path.project_root", project_root())
    config.setdefault("path.data_root", data_root(config))
    if legacy_project_root() and not config.get("path.legacy_project_root"):
        config["path.legacy_project_root"] = legacy_project_root()
    config = rewrite_paths(config, config)
    if args.wrong_key_strategy:
        config["crypto.wrong_key_strategy"] = str(args.wrong_key_strategy)
    if args.near_key_eps is not None:
        config["crypto.eval_near_key_eps"] = float(args.near_key_eps)


    config["local_workspace"] = os.path.join(args.workspace, args.version)
    os.makedirs(config["local_workspace"], exist_ok=True)
    config["current_epoch"] = 0
    config["datatype"] = resolve_datatype(args.config_path, config)
    config["training.stages"] = ["crypto"]

    ckpt_path = args.checkpoint if os.path.isabs(args.checkpoint) else os.path.join(config["local_workspace"], args.checkpoint)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    config["training.pretrained_checkpoint_path"] = ckpt_path
    config["training.allow_workspace_resume"] = False
    config["training.fail_on_workspace_resume"] = False

    logger = build_logger()
    config["logger"] = logger
    logger.info(f"Using checkpoint: {ckpt_path}")

    from dataset.nersemble import NeRSembleData
    from joint_trainer import JointTrainer

    data_dict = {"nersemble": NeRSembleData}
    if config["datatype"] not in data_dict:
        raise ValueError(f"Not supported datatype: {config['datatype']}")
    Data = data_dict[config["datatype"]]


    train_set = Data(config)
    val_set = Data(config, split="val")
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    trainer = JointTrainer(
        config,
        logger,
        train_set.radius,
        all_flame_params=train_set.load_all_flame_params(),
        is_val=True,
    )
    trainer.set_eval()


    metric_device = torch.device(args.metric_device if args.metric_device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"Metric device: {metric_device}")
    if LPIPS is not None:
        logger.info("Loading LPIPS...")
        loss_fn_lpips = LPIPS(net="alex").to(metric_device)
    else:
        logger.warning("LPIPS unavailable; lpips_A_Ahat will be NaN.")
        loss_fn_lpips = None

    id_net_names = parse_id_net_names(args.id_nets)
    id_models = load_identity_models(
        id_net_names,
        metric_device,
        logger,
        arcface_onnx_path=args.arcface_onnx_path,
        adaface_model_path=args.adaface_model_path,
    )
    primary_id_net = next(iter(id_models.keys()), None)
    if primary_id_net is None:
        logger.warning("No identity evaluator loaded; ID metrics will be NaN.")
    else:
        logger.info(f"Primary identity evaluator for backward-compatible aliases: {primary_id_net}")

    save_dir = os.path.join(config["local_workspace"], args.eval_tag)
    visual_dir = os.path.join(save_dir, "visuals")
    os.makedirs(visual_dir, exist_ok=True)

    csv_path = os.path.join(save_dir, "metrics.csv")
    csv_file = open(csv_path, "w", newline="")
    fieldnames = [
        "id",
        "lpips_A_Ahat",
        "psnr_A_Ahat",
        "ssim_A_Ahat",
        "id_sim_A_C",
        "id_sim_A_Ahat",
        "id_sim_A_wrong",
        "lowfreq_delta_A_C",
        "highfreq_delta_A_C",
        "low_high_ratio_A_C",
        "artifact_proxy_A_C",
        "region_lowfreq_delta_A_C",
        "lowfreq_delta_A_Ahat",
        "highfreq_delta_A_Ahat",
        "region_lowfreq_delta_A_Ahat",
        "pass_anon_band",
        "pass_recovery",
        "pass_wrong",
        "pass_artifact_proxy",

        "lpips",
        "psnr",
        "ssim",
        "id_sim",
    ]
    for name in id_models.keys():
        fieldnames.extend([
            f"id_{name}_A_C",
            f"id_{name}_A_Ahat",
            f"id_{name}_A_wrong",
        ])
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    sums = {}
    counts = {}
    anon_low = float(config.get("crypto.eval_anon_low", config.get("crypto.anon_band_low", 0.26)))
    anon_high = float(config.get("crypto.eval_anon_high", config.get("crypto.anon_band_high", 0.52)))
    ahat_min = float(config.get("crypto.eval_ahat_min", 0.90))
    wrong_max = float(config.get("crypto.eval_wrong_max", 0.45))
    artifact_proxy_max = float(config.get("crypto.eval_artifact_proxy_max", 1.20))

    logger.info(f"Starting evaluation on {len(val_loader)} batches...")
    torch.set_grad_enabled(False)
    sample_count = 0
    with torch.no_grad():
        for i, items in enumerate(tqdm(val_loader)):
            if args.fast_dev_run and i >= 5:
                break

            trainer.set_data(items)
            outputs = trainer.network_forward(is_val=True)
            if "enc" not in outputs:
                logger.warning(f"Skip batch {i}: crypto outputs not found.")
                continue

            img_A = trainer.img
            img_C = outputs["enc"]["render_fuse"]
            img_A_hat = outputs["dec"]["render_fuse"]
            img_wrong = outputs.get("wrong", {}).get("render_fuse", None)

            img_A_bchw = to_bchw(img_A)
            img_C_bchw = to_bchw(img_C)
            img_A_hat_bchw = to_bchw(img_A_hat)
            img_wrong_bchw = to_bchw(img_wrong) if img_wrong is not None else None


            if loss_fn_lpips is not None:
                lpips_val = loss_fn_lpips(
                    img_A_bchw.to(metric_device) * 2.0 - 1.0,
                    img_A_hat_bchw.to(metric_device) * 2.0 - 1.0,
                ).mean().item()
            else:
                lpips_val = float("nan")

            np_A = to_hwc_numpy(img_A)
            np_A_hat = to_hwc_numpy(img_A_hat)
            np_C = to_hwc_numpy(img_C)
            np_wrong = to_hwc_numpy(img_wrong) if img_wrong is not None else None
            psnr_val = compute_psnr(np_A, np_A_hat)
            ssim_val = compute_ssim(np_A, np_A_hat)

            face_mask = central_face_mask(np_A.shape[0], np_A.shape[1])
            ac_struct = low_high_metrics(np_A, np_C, face_mask)
            aa_struct = low_high_metrics(np_A, np_A_hat, face_mask)
            region_ac = region_lowfreq_delta(np_A, np_C, face_mask)
            region_aa = region_lowfreq_delta(np_A, np_A_hat, face_mask)

            id_sims = compute_identity_sims(
                id_models,
                metric_device,
                img_A_bchw,
                img_C_bchw,
                img_A_hat_bchw,
                img_wrong_bchw,
            )
            if primary_id_net is not None:
                id_sim_A_C = id_sims.get(f"id_{primary_id_net}_A_C", float("nan"))
                id_sim_A_Ahat = id_sims.get(f"id_{primary_id_net}_A_Ahat", float("nan"))
                id_sim_A_wrong = id_sims.get(f"id_{primary_id_net}_A_wrong", float("nan"))
            else:
                id_sim_A_C = float("nan")
                id_sim_A_Ahat = float("nan")
                id_sim_A_wrong = float("nan")

            pass_anon = int((not np.isnan(id_sim_A_C)) and anon_low <= id_sim_A_C <= anon_high)
            pass_recovery = int((not np.isnan(id_sim_A_Ahat)) and id_sim_A_Ahat >= ahat_min)
            pass_wrong = int(np.isnan(id_sim_A_wrong) or id_sim_A_wrong <= wrong_max)
            pass_artifact = int(ac_struct["artifact_proxy"] <= artifact_proxy_max)

            row = {
                "id": i,
                "lpips_A_Ahat": lpips_val,
                "psnr_A_Ahat": psnr_val,
                "ssim_A_Ahat": ssim_val,
                "id_sim_A_C": id_sim_A_C,
                "id_sim_A_Ahat": id_sim_A_Ahat,
                "id_sim_A_wrong": id_sim_A_wrong,
                "lowfreq_delta_A_C": ac_struct["lowfreq_delta"],
                "highfreq_delta_A_C": ac_struct["highfreq_delta"],
                "low_high_ratio_A_C": ac_struct["low_high_ratio"],
                "artifact_proxy_A_C": ac_struct["artifact_proxy"],
                "region_lowfreq_delta_A_C": region_ac,
                "lowfreq_delta_A_Ahat": aa_struct["lowfreq_delta"],
                "highfreq_delta_A_Ahat": aa_struct["highfreq_delta"],
                "region_lowfreq_delta_A_Ahat": region_aa,
                "pass_anon_band": pass_anon,
                "pass_recovery": pass_recovery,
                "pass_wrong": pass_wrong,
                "pass_artifact_proxy": pass_artifact,
                "lpips": lpips_val,
                "psnr": psnr_val,
                "ssim": ssim_val,
                "id_sim": id_sim_A_C,
            }
            row.update(id_sims)
            writer.writerow(row)
            sample_count += 1
            for key, value in row.items():
                if key != "id":
                    update_metric(sums, counts, key, value)

            if i % 10 == 0 or args.fast_dev_run:
                low_delta = heatmap(cv2.GaussianBlur(np_C, (31, 31), 0) - cv2.GaussianBlur(np_A, (31, 31), 0))
                high_delta = heatmap((np_C - cv2.GaussianBlur(np_C, (31, 31), 0)) - (np_A - cv2.GaussianBlur(np_A, (31, 31), 0)))
                panels = [np_A, np_C, np_A_hat]
                if np_wrong is not None:
                    panels.append(np_wrong)
                panels = [(p * 255.0).astype(np.uint8) for p in panels]
                panels.extend([low_delta, high_delta])
                combined = np.concatenate(panels, axis=1)


                cv2.imwrite(os.path.join(visual_dir, f"combined_{i:04d}.jpg"), combined)

    csv_file.close()

    summary = {}
    logger.info("Evaluation Summary:")
    for key in fieldnames:
        if key == "id":
            continue
        if counts.get(key, 0) > 0:
            summary[key] = sums[key] / counts[key]
            logger.info(f"  {key}: {summary[key]:.6f}")
        else:
            summary[key] = None
            logger.info(f"  {key}: N/A")
    summary.update(
        {
            "gate_anon_low": anon_low,
            "gate_anon_high": anon_high,
            "gate_ahat_min": ahat_min,
            "gate_wrong_max": wrong_max,
            "gate_artifact_proxy_max": artifact_proxy_max,
            "eval_tag": args.eval_tag,
            "eval_seed": int(args.eval_seed),
            "num_samples": sample_count,
            "wrong_key_strategy": config.get("crypto.wrong_key_strategy", None),
            "near_key_eps": config.get("crypto.eval_near_key_eps", None),
            "id_nets_requested": id_net_names,
            "id_nets_loaded": list(id_models.keys()),
            "primary_id_net": primary_id_net,
            "arcface_onnx_path": args.arcface_onnx_path,
            "adaface_model_path": args.adaface_model_path,
        }
    )
    summary_path = os.path.join(save_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    logger.info(f"Saved per-sample metrics: {csv_path}")
    logger.info(f"Saved summary: {summary_path}")
    logger.info(f"Saved visual results dir: {visual_dir}")


if __name__ == "__main__":
    main()
