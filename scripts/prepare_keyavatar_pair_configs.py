#!/usr/bin/env python3
"""Optionally generate resolved KeyAvatar AB configs from the shared preset.

The standard release workflow uses configs/keyavatar.yaml directly with
--source_id and --target_id.  This helper is only for users who want materialized
per-pair config files for inspection or archival.
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "data"
DEFAULT_TEMPLATE = ROOT / "configs" / "keyavatar.yaml"
DEFAULT_PAIRS = ROOT / "scripts/main_pairs_45.txt"
DEFAULT_CONFIG_DIR = ROOT / "configs" / "resolved_pairs"


def first_match(pattern: str, fallback: str) -> str:
    matches = sorted(glob.glob(pattern))
    return matches[0] if matches else fallback


def subject_data_root(data_root: Path, sid: str) -> str:
    fallback = data_root / "nersemble" / sid / f"UNION10_{sid}_EMO1234EXP234589_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine"
    return first_match(str(data_root / "nersemble" / sid / f"UNION10_{sid}_*"), str(fallback))


def canonical_flame_path(data_root: Path, sid: str) -> str:
    fallback = data_root / "nersemble" / sid / f"{sid}_EMO-1_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine" / "flame_param/00000.npz"
    return first_match(str(data_root / "nersemble" / sid / f"{sid}_*" / "flame_param/00000.npz"), str(fallback))


def target_views(root: Path, data_root: Path, tid: str) -> list[dict[str, str]]:
    candidates = [root / "targets" / tid, data_root / "targets" / tid]
    target_dir = next((p for p in candidates if p.is_dir()), candidates[0])
    imgs = sorted(target_dir.glob("view_*.png"))
    if not imgs:
        imgs = [target_dir / f"view_{i:03d}.png" for i in range(5)]
    return [{"image_path": str(p), "target_id": tid} for p in imgs]


def update_pair_config(template: dict, sid: str, tid: str, args: argparse.Namespace) -> dict:
    cfg = dict(template)
    data_root = Path(args.data_root).resolve()
    version = f"{args.version_prefix}_{sid}_to_{tid}"
    local_workspace = Path(args.workspace_root).resolve() / version

    views = target_views(ROOT, data_root, tid)
    mid_idx = min(2, len(views) - 1)

    cfg["path.project_root"] = str(ROOT)
    cfg["path.data_root"] = str(data_root)
    if args.legacy_root:
        cfg["path.legacy_project_root"] = str(args.legacy_root)
    else:
        cfg.pop("path.legacy_project_root", None)
    cfg["pipe.use_hair"] = False
    cfg["data.root"] = subject_data_root(data_root, sid)
    cfg["data.canonical_flame_path"] = canonical_flame_path(data_root, sid)
    cfg["training.pretrained_checkpoint_path"] = str(
        data_root / "mega_output" / sid / f"train_{sid}_b16_MeGA/checkpoint_latest.pth"
    )
    cfg["crypto.target_ckpt_path"] = str(
        data_root / "mega_output" / tid / f"train_{tid}_b16_MeGA/checkpoint_latest.pth"
    )
    cfg["crypto.target_flame_params_path"] = str(
        data_root / "mega_output" / tid / f"train_{tid}_b16_MeGA/flame_params.npz"
    )
    cfg["crypto.teacher_dir"] = str(data_root / "teacher_seq" / f"{sid}_to_{tid}" / "renders")
    cfg["crypto.targets"] = views
    cfg["crypto.mid_B_path"] = views[mid_idx]["image_path"]
    cfg["local_workspace"] = str(local_workspace)
    cfg["log_file"] = str(local_workspace / "training.log")
    return cfg


def read_pairs(path: Path) -> list[tuple[str, str]]:
    pairs = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        sid, tid = line.split()[:2]
        pairs.append((sid, tid))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate KeyAvatar Stage2W geometry-delta AB configs.")
    parser.add_argument("--template", default=str(DEFAULT_TEMPLATE))
    parser.add_argument("--pairs-file", default=str(DEFAULT_PAIRS))
    parser.add_argument("--output-config-dir", default=str(DEFAULT_CONFIG_DIR))
    parser.add_argument("--workspace-root", default=str(ROOT / "workspace"))
    parser.add_argument("--version-prefix", default="keyavatar")
    parser.add_argument("--data-root", default=os.environ.get("KEYAVATAR_DATA_ROOT", str(DEFAULT_DATA_ROOT)))
    parser.add_argument(
        "--legacy-root",
        default=os.environ.get("KEYAVATAR_LEGACY_ROOT", ""),
        help="Optional compatibility root for old absolute configs. Empty by default for public releases.",
    )
    args = parser.parse_args()

    with open(args.template, "r") as f:
        template = yaml.safe_load(f)

    output_dir = Path(args.output_config_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for sid, tid in read_pairs(Path(args.pairs_file)):
        cfg = update_pair_config(template, sid, tid, args)
        out_path = output_dir / f"keyavatar_{sid}_to_{tid}.yaml"
        with open(out_path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=True)
        print(out_path)


if __name__ == "__main__":
    main()
