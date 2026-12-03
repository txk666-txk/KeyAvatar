#!/usr/bin/env python3
"""Check that a KeyAvatar release checkout has the downloaded resources needed to run.

The repository intentionally does not vendor Nersemble frames, pretrained MeGA
avatars, teacher sequences, FLAME assets, or identity-recognition weights. By
default, these resources are expected under KeyAvatar/data and KeyAvatar/models.
This script verifies the expected layout before a long training/evaluation run.
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "data"
DEFAULT_PAIRS = ROOT / "scripts" / "main_pairs_45.txt"
DEFAULT_CONFIG = ROOT / "configs" / "keyavatar.yaml"
LEGACY_ROOT = os.environ.get("KEYAVATAR_LEGACY_ROOT", "").rstrip(os.sep)


def read_pairs(path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        sid, tid = line.split()[:2]
        pairs.append((sid, tid))
    return pairs


def require_path(path: Path, label: str, missing: list[str], *, glob_ok: bool = False) -> None:
    if glob_ok:
        if glob.glob(str(path)):
            return
    elif path.exists():
        return
    missing.append(f"{label}: {path}")


def check_config(cfg_path: Path, missing: list[str], warnings: list[str]) -> None:
    require_path(cfg_path, "KeyAvatar config", missing)
    if not cfg_path.exists():
        return

    text = cfg_path.read_text()
    if LEGACY_ROOT and LEGACY_ROOT in text:
        warnings.append(f"legacy absolute path remains in {cfg_path.relative_to(ROOT)}")

    cfg = yaml.safe_load(text)
    expected = {
        "pipe.use_hair": False,
        "data.per_gpu_batch_size": 3,
        "training.use_amp": True,
        "training.amp_dtype": "fp16",
        "training.max_steps": 10000,
        "training.visual_interval": 50,
        "training.eval_interval": 2000,
        "training.allow_workspace_resume": True,
        "crypto.stage2w_geomdelta_ab": True,
        "crypto.stage2w_finalclean_structure": True,
        "crypto.target_aware_coupling": True,
        "crypto.region_identity_adapter_enable": True,
        "crypto.geometry_identity_carrier_enable": True,
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            warnings.append(f"{cfg_path.relative_to(ROOT)} has {key}={cfg.get(key)!r}, expected {value!r}")

    disabled_legacy = [
        "crypto.b2_enable",
        "crypto.b3_enable",
        "crypto.b4_enable",
        "crypto.b6_two_stage_enable",
        "crypto.s3_strong_enable",
        "crypto.wrong_to_c_enable",
        "crypto.path_split_enable",
        "crypto.region_decoder_enable",
    ]
    for key in disabled_legacy:
        if cfg.get(key):
            warnings.append(f"{cfg_path.relative_to(ROOT)} unexpectedly enables legacy switch {key}")


def check_external_resources(
    pairs: list[tuple[str, str]],
    data_root: Path,
    model_root: Path,
    missing: list[str],
    warnings: list[str],
    strict_eval: bool,
    require_teacher: bool,
) -> None:
    for dirname in ["nersemble", "mega_output", "face-data"]:
        require_path(data_root / dirname, f"resource {dirname}/", missing)
    if require_teacher:
        require_path(data_root / "teacher_seq", "resource teacher_seq/", missing)
    elif not (data_root / "teacher_seq").exists():
        warnings.append(
            f"teacher_seq/ is not present under {data_root}; it will be created by scripts/render_teacher_sequence.py"
        )

    required_face_data = [
        "face-data/unwrap_uv_idx_v_idx.npy",
        "face-data/unwrap_uv_idx_bw.npy",
        "face-data/flame/lower_neck_bottom_face_idcs.npy",
        "face-data/flame/FLAME_masks_mouth.pkl",
        "face-data/flame2023/landmark_embedding_with_eyes.npy",
        "face-data/flame2023/flame2023.pkl",
    ]
    for rel in required_face_data:
        require_path(data_root / rel, rel, missing)

    subjects = sorted({sid for sid, _ in pairs} | {tid for _, tid in pairs})
    for sid in subjects:
        require_path(
            data_root / "mega_output" / sid / f"train_{sid}_b16_MeGA" / "checkpoint_latest.pth",
            f"source/target avatar checkpoint {sid}",
            missing,
        )
        require_path(
            data_root / "mega_output" / sid / f"train_{sid}_b16_MeGA" / "flame_params.npz",
            f"target FLAME params {sid}",
            missing,
        )
        require_path(
            data_root / "nersemble" / sid / f"UNION10_{sid}_*",
            f"Nersemble UNION10 source data {sid}",
            missing,
            glob_ok=True,
        )
        require_path(
            data_root / "nersemble" / sid / f"{sid}_*" / "flame_param" / "00000.npz",
            f"Nersemble canonical FLAME {sid}",
            missing,
            glob_ok=True,
        )
        for i in range(5):
            require_path(ROOT / "targets" / sid / f"view_{i:03d}.png", f"checked-in target view {sid}/view_{i:03d}.png", missing)

    for sid, tid in pairs:
        teacher_path = data_root / "teacher_seq" / f"{sid}_to_{tid}" / "renders"
        if require_teacher:
            require_path(teacher_path, f"teacher sequence renders {sid}->{tid}", missing)
        elif not teacher_path.exists():
            warnings.append(
                f"teacher sequence not rendered yet: {teacher_path}; "
                f"run scripts/render_teacher_sequence.py --source-id {sid} --target-id {tid}"
            )

    require_path(
        model_root / "facenet_pytorch" / "20180402-114759-vggface2.pt",
        "FaceNet VGGFace2 weight for training/evaluation",
        missing,
    )
    eval_weights = [
        (model_root / "insightface" / "buffalo_l" / "w600k_r50.onnx", "InsightFace ArcFace ONNX"),
        (
            model_root / "adaface" / "cvlface_adaface_ir50_ms1mv2" / "pretrained_model" / "model.pt",
            "AdaFace IR50 weight",
        ),
    ]
    for path, label in eval_weights:
        if strict_eval:
            require_path(path, label, missing)
        elif not path.exists():
            warnings.append(f"optional evaluator missing: {label}: {path}")


def check_build_cache(warnings: list[str]) -> None:
    cache_dir = ROOT / "submodules" / "nvdiffrast" / "tmp"
    cached = sorted(cache_dir.glob("**/*")) if cache_dir.exists() else []
    cached_files = [p for p in cached if p.is_file()]
    if cached_files:
        warnings.append(
            "nvdiffrast build cache is present; remove submodules/nvdiffrast/tmp before publishing"
        )
    build_dir = ROOT / "submodules" / "nvdiffrast" / "build"
    built = sorted(build_dir.glob("**/*")) if build_dir.exists() else []
    built_files = [p for p in built if p.is_file()]
    if built_files:
        warnings.append(
            "nvdiffrast build directory is present; remove submodules/nvdiffrast/build before publishing"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate KeyAvatar release resources.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--pairs-file", default=str(DEFAULT_PAIRS))
    parser.add_argument("--data-root", default=os.environ.get("KEYAVATAR_DATA_ROOT", str(DEFAULT_DATA_ROOT)))
    parser.add_argument("--model-root", default=os.environ.get("KEYAVATAR_MODEL_ROOT", str(ROOT / "models")))
    parser.add_argument("--strict-eval", action="store_true", help="Require ArcFace/AdaFace evaluator weights.")
    parser.add_argument(
        "--require-teacher",
        action="store_true",
        help="Fail if pre-rendered teacher sequences are missing instead of treating them as renderable artifacts.",
    )
    args = parser.parse_args()

    pairs = read_pairs(Path(args.pairs_file))
    missing: list[str] = []
    warnings: list[str] = []

    check_config(Path(args.config), missing, warnings)
    check_external_resources(
        pairs,
        Path(args.data_root),
        Path(args.model_root),
        missing,
        warnings,
        args.strict_eval,
        args.require_teacher,
    )
    check_build_cache(warnings)

    print(f"[KeyAvatar release check] pairs={len(pairs)}")
    print(f"  data_root : {Path(args.data_root)}")
    print(f"  model_root: {Path(args.model_root)}")
    if warnings:
        print("\n[WARNINGS]")
        for item in warnings:
            print(f"- {item}")
    if missing:
        print("\n[MISSING]")
        for item in missing:
            print(f"- {item}")
        raise SystemExit(1)
    print("\n[OK] Required KeyAvatar resources are present.")


if __name__ == "__main__":
    main()
