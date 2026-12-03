#!/usr/bin/env python3
"""Render KeyAvatar teacher sequences from pretrained MeGA avatar checkpoints.

The script drives the surrogate/target MeGA avatar with the source NeRSemble
motion and camera stream, then writes PNG files under
data/teacher_seq/<source>_to_<target>/.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "data"
sys.path.insert(0, str(ROOT))

from dataset.cameras import Camera
from networks.meshface.facewrapper import MeshFaceWrapper
from utils import fov2focal, seed_everything


LEGACY_ROOT = os.environ.get("KEYAVATAR_LEGACY_ROOT", "").rstrip(os.sep)


def normalize_id(value: str) -> str:
    value = str(value).strip()
    return f"{int(value):03d}" if value.isdigit() else value


def first_match(pattern: str, fallback: Path) -> Path:
    import glob

    matches = sorted(glob.glob(pattern))
    return Path(matches[0]) if matches else fallback


def source_sequence_root(data_root: Path, sid: str) -> Path:
    fallback = data_root / "nersemble" / sid / (
        f"UNION10_{sid}_EMO1234EXP234589_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine"
    )
    return first_match(str(data_root / "nersemble" / sid / f"UNION10_{sid}_*"), fallback)


def canonical_flame_path(data_root: Path, sid: str) -> Path:
    fallback = data_root / "nersemble" / sid / (
        f"{sid}_EMO-1_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine"
    ) / "flame_param" / "00000.npz"
    return first_match(str(data_root / "nersemble" / sid / f"{sid}_*" / "flame_param" / "00000.npz"), fallback)


def checkpoint_path(data_root: Path, sid: str) -> Path:
    return data_root / "mega_output" / sid / f"train_{sid}_b16_MeGA" / "checkpoint_latest.pth"


def replace_legacy_path(value: str, data_root: Path) -> str:
    if not LEGACY_ROOT or not value.startswith(LEGACY_ROOT + os.sep):
        return value
    if os.path.exists(value):
        return value
    rel = os.path.relpath(value, LEGACY_ROOT)
    return str(data_root / rel)


def rewrite_paths(obj, data_root: Path):
    if isinstance(obj, dict):
        return {k: rewrite_paths(v, data_root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rewrite_paths(v, data_root) for v in obj]
    if isinstance(obj, str):
        return replace_legacy_path(obj, data_root)
    return obj


def load_target_config(checkpoint: Path, data_root: Path, target_id: str) -> dict:
    cfg_path = checkpoint.parent / "params.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"missing target params.yaml next to checkpoint: {cfg_path}")
    with cfg_path.open("r") as f:
        cfg = yaml.safe_load(f)
    cfg = rewrite_paths(cfg, data_root)
    cfg["training.pretrained_checkpoint_path"] = str(checkpoint)
    cfg["local_workspace"] = str(checkpoint.parent)
    cfg["data.root"] = str(source_sequence_root(data_root, target_id))
    cfg["data.canonical_flame_path"] = str(canonical_flame_path(data_root, target_id))
    cfg["data.load_images"] = False
    cfg["data.per_gpu_batch_size"] = 1
    cfg["pipe.use_hair"] = False
    cfg.setdefault("pipe.neutral_hair", False)
    cfg.setdefault("training.neural_texture", True)
    cfg.setdefault("training.tex_ch", 12)
    if bool(cfg.get("pipe.neutral_hair", False)):
        raise ValueError("Teacher rendering in the KeyAvatar release supports face-only MeGA checkpoints, not neutral-hair checkpoints.")
    return cfg


def torch_load_checkpoint(path: Path) -> dict:
    try:
        return torch.load(str(path), map_location=lambda storage, loc: storage.cpu(), weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=lambda storage, loc: storage.cpu())


def load_motion_frames(motionfile: Path, cfg: dict, *, all_cameras: bool, with_pose: bool) -> list[dict]:
    basedir = motionfile.parent
    with motionfile.open("r") as f:
        contents = json.load(f)
    frames = contents["frames"]

    primary_camera_id = None
    if not all_cameras:
        for frame in frames:
            if "camera_id" in frame:
                primary_camera_id = frame["camera_id"]
                break

    motion_list = []
    seen_timesteps = set()
    for frame in frames:
        if "timestep_index" not in frame:
            continue
        if not all_cameras:
            if primary_camera_id is None:
                if frame["timestep_index"] in seen_timesteps:
                    continue
                seen_timesteps.add(frame["timestep_index"])
            elif frame.get("camera_id") != primary_camera_id:
                continue

        flame_param = dict(np.load(basedir / frame["flame_param_path"], allow_pickle=True))
        if not with_pose:
            flame_param["neck_pose"][:] = 0.0
            flame_param["rotation"][:] = 0.0
            flame_param["translation"][:] = 0.0

        img_w, img_h = int(cfg["data.img_w"]), int(cfg["data.img_h"])
        rate_w = img_w / frame["w"]
        rate_h = img_h / frame["h"]
        cx, cy = frame["cx"] * rate_w, frame["cy"] * rate_h
        fx = fov2focal(frame["camera_angle_x"], img_w)
        fy = fov2focal(frame["camera_angle_y"], img_h)
        intr = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        c2w = np.array(frame["transform_matrix"], dtype=np.float32)
        c2w[:3, 1:3] *= -1

        full_path = os.path.normpath(str(basedir / frame["file_path"]))
        rel_path = os.path.relpath(full_path, str(basedir))
        name = os.path.splitext(rel_path)[0]
        name = name.replace(os.sep, "__").replace("/", "__").replace("\\", "__")
        motion_list.append(
            {
                "name": name,
                "timestep": int(frame["timestep_index"]),
                "camera_id": frame.get("camera_id", ""),
                "flame_param": flame_param,
                "c2w": c2w,
                "intr": intr,
            }
        )
    return motion_list


def as_cuda_flame_params(flame_param: dict, shape_param: np.ndarray) -> dict:
    item = dict(flame_param)
    item["shape"] = shape_param
    out = {}
    for key, value in item.items():
        tensor = torch.from_numpy(np.asarray(value)).float().cuda()
        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)
        out[key] = tensor
    return out


def make_camera(cfg: dict, c2w: np.ndarray, intr: np.ndarray, name: str) -> tuple[list[Camera], torch.Tensor]:
    w2c = torch.from_numpy(np.linalg.inv(c2w)).float().cuda()
    cam = Camera(
        R=w2c[:3, :3],
        t=w2c[:3, 3],
        intr=intr,
        zfar=100.0,
        znear=0.01,
        img_h=int(cfg["data.img_h"]),
        img_w=int(cfg["data.img_w"]),
        name=name,
    )
    campos = c2w[:3, 3]
    view = campos / np.linalg.norm(campos)
    view = np.tile(view, (8, 8, 1)).transpose((2, 0, 1))
    return [cam], torch.from_numpy(view[None]).float().cuda()


def raster_face_to_rgb(facewrapper: MeshFaceWrapper, rasterized_face: dict, cfg: dict) -> tuple[torch.Tensor, torch.Tensor]:
    valid = rasterized_face["valid_nograd"]
    s_id = 3 if bool(cfg.get("flame.xyz_cond", False)) else 0
    rasterized_xyz = rasterized_face["neural_img"][..., :s_id]
    rasterized_uv = rasterized_face["neural_img"][..., s_id : s_id + 2]
    if rasterized_xyz.shape[-1] < 3:
        rasterized_xyz = torch.zeros((*valid.shape, 3), device=valid.device, dtype=rasterized_uv.dtype)

    neural_features = rasterized_face["neural_features"]
    rasterized_features = F.grid_sample(neural_features, rasterized_uv, mode="bilinear", align_corners=True)
    valid_xyz = rasterized_xyz[valid]
    valid_uv = rasterized_uv[valid]
    valid_features = rasterized_features.permute((0, 2, 3, 1))[valid]
    tex_ch = int(cfg["training.tex_ch"]) if bool(cfg.get("training.neural_texture", True)) else 3
    valid_tex = valid_features[..., :tex_ch]
    rendered_face = facewrapper.feats2rgbs(valid_xyz, valid_uv, valid_tex, valid, decoder_role="main")
    mask = torch.clamp(valid.float(), 0.0, 1.0)
    render = rendered_face * mask[..., None] + (1.0 - mask[..., None])
    return render, mask


def save_bhwc_png(path: Path, tensor: torch.Tensor) -> None:
    arr = tensor[0].detach().cpu().numpy()
    arr = np.clip(arr, 0.0, 1.0)


    arr_u8 = np.rint(arr * 255.0).astype(np.uint8)
    if not cv2.imwrite(str(path), arr_u8):
        raise IOError(f"failed to write image: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render KeyAvatar teacher sequence from a target MeGA checkpoint.")
    parser.add_argument("--source-id", "--source_id", required=True)
    parser.add_argument("--target-id", "--target_id", required=True)
    parser.add_argument("--data-root", default=os.environ.get("KEYAVATAR_DATA_ROOT", str(DEFAULT_DATA_ROOT)))
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--motionfile", default="")
    parser.add_argument("--outdir", default="")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--num-frames", type=int, default=-1)
    parser.add_argument("--all-cameras", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--with-pose", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    sid = normalize_id(args.source_id)
    tid = normalize_id(args.target_id)
    pair = f"{sid}_to_{tid}"
    data_root = Path(args.data_root).resolve()
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else checkpoint_path(data_root, tid)
    src_root = source_sequence_root(data_root, sid)
    motionfile = Path(args.motionfile).resolve() if args.motionfile else src_root / f"transforms_{args.split}.json"
    outdir = Path(args.outdir).resolve() if args.outdir else data_root / "teacher_seq" / pair
    renders_dir = outdir / "renders"
    masks_dir = outdir / "rastmasks"

    for label, path in {
        "target checkpoint": checkpoint,
        "target params": checkpoint.parent / "params.yaml",
        "target flame params": checkpoint.parent / "flame_params.npz",
        "source motion file": motionfile,
        "target canonical flame": canonical_flame_path(data_root, tid),
    }.items():
        if not path.exists():
            raise FileNotFoundError(f"missing {label}: {path}")
    if renders_dir.exists() and any(renders_dir.glob("*.png")) and not args.overwrite:
        raise FileExistsError(f"teacher renders already exist: {renders_dir}; pass --overwrite to replace/add files")
    renders_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = load_target_config(checkpoint, data_root, tid)
    facewrapper = MeshFaceWrapper(
        cfg,
        move_eyes=bool(cfg.get("flame.move_eyes", False)),
        xyz_cond=bool(cfg.get("flame.xyz_cond", False)),
        painting=False,
    )
    state = torch_load_checkpoint(checkpoint)
    facewrapper.restore_models(state)
    facewrapper.set_eval()

    shape_param = np.load(checkpoint.parent / "flame_params.npz")["shape"]
    motions = load_motion_frames(motionfile, cfg, all_cameras=args.all_cameras, with_pose=args.with_pose)
    if args.num_frames > 0:
        motions = motions[: args.num_frames]
    if not motions:
        raise RuntimeError(f"no motion frames loaded from {motionfile}")

    with torch.no_grad():
        for motion in tqdm(motions, desc=f"render teacher {pair}"):
            flame_params = as_cuda_flame_params(motion["flame_param"], shape_param)
            cameras, view = make_camera(cfg, motion["c2w"], motion["intr"], motion["name"])
            rasterized_face, _ = facewrapper.render(cameras, flame_params, view, [1.0, 1.0, 1.0], use_crypto=False)
            render, mask = raster_face_to_rgb(facewrapper, rasterized_face, cfg)
            save_bhwc_png(renders_dir / f"{motion['name']}.png", render)
            save_bhwc_png(masks_dir / f"{motion['name']}.png", mask[..., None].expand(-1, -1, -1, 3))

    manifest = {
        "source_id": sid,
        "target_id": tid,
        "pair": pair,
        "checkpoint": str(checkpoint),
        "motionfile": str(motionfile),
        "outdir": str(outdir),
        "all_cameras": bool(args.all_cameras),
        "with_pose": bool(args.with_pose),
        "image_channel_order": "BGR project tensor convention",
        "num_rendered": len(motions),
    }
    (outdir / "render_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] rendered {len(motions)} teacher frames to {renders_dir}")


if __name__ == "__main__":
    main()
