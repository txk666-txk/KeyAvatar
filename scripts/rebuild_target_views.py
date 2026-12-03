#!/usr/bin/env python3
import argparse
import glob
import os
import shutil
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ViewPlan:
    view_name: str
    seq_tag: str
    camera_id: str
    camera_suffix: str
    percentile: float


PLAN = [
    ViewPlan("view_000.png", "EMO-2", "cam_222200042", "00", 20.0),
    ViewPlan("view_001.png", "EMO-4", "cam_222200044", "01", 20.0),
    ViewPlan("view_002.png", "EMO-1", "cam_222200046", "02", 0.0),
    ViewPlan("view_003.png", "EXP-3", "cam_222200045", "14", 25.0),
    ViewPlan("view_004.png", "EXP-5", "cam_222200041", "07", 25.0),
]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_ROOT = os.path.join(ROOT, "data")


def list_subject_ids(target_root: str, subject_ids_arg: str) -> list[str]:
    if subject_ids_arg:
        return [s.strip() for s in subject_ids_arg.split(",") if s.strip()]
    subs = []
    for name in sorted(os.listdir(target_root)):
        if name.isdigit() and os.path.isdir(os.path.join(target_root, name)):
            subs.append(name)
    return subs


def pick_frame(seq_dir: str, camera_suffix: str, percentile: float) -> str:
    pattern = os.path.join(seq_dir, f"*_{camera_suffix}.png")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files match {pattern}")
    if percentile <= 0:
        return files[0]

    stride = max(1, len(files) // 96)
    sampled = files[::stride]
    if sampled[-1] != files[-1]:
        sampled.append(files[-1])

    base = np.asarray(Image.open(files[0]).resize((64, 64)).convert("L"), dtype=np.float32)
    diffs = []
    for fp in sampled:
        arr = np.asarray(Image.open(fp).resize((64, 64)).convert("L"), dtype=np.float32)
        diffs.append(float(np.mean(np.abs(arr - base))))
    target = float(np.percentile(np.asarray(diffs, dtype=np.float32), percentile))
    idx = min(range(len(sampled)), key=lambda i: abs(diffs[i] - target))
    return sampled[idx]


def find_sequence_dir(root: str, sid: str, seq_tag: str) -> str:
    pattern = os.path.join(
        root,
        "nersemble",
        sid,
        f"{sid}_{seq_tag}_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine",
    )
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"missing sequence dir: {pattern}")
    return matches[0]


def backup_meta(target_dir: str) -> None:
    src = os.path.join(target_dir, "selection_meta.txt")
    dst = os.path.join(target_dir, "selection_meta.first_ts_backup.txt")
    if os.path.isfile(src) and not os.path.isfile(dst):
        shutil.copyfile(src, dst)


def rebuild_subject(data_root: str, target_root: str, sid: str) -> list[str]:
    target_dir = os.path.join(target_root, sid)
    os.makedirs(target_dir, exist_ok=True)
    backup_meta(target_dir)

    meta_lines = []
    for plan in PLAN:
        print(f"[INFO] {sid} {plan.view_name} <- {plan.seq_tag} {plan.camera_suffix} p={plan.percentile}", flush=True)
        seq_dir = os.path.join(find_sequence_dir(data_root, sid, plan.seq_tag), "images")
        src = pick_frame(seq_dir, plan.camera_suffix, plan.percentile)
        dst = os.path.join(target_dir, plan.view_name)
        shutil.copyfile(src, dst)
        meta_lines.append(f"{plan.view_name},{plan.camera_id},{src}")

    with open(os.path.join(target_dir, "selection_meta.txt"), "w", encoding="utf-8") as fw:
        fw.write("\n".join(meta_lines) + "\n")
    return meta_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild MeGA target identity view folders.")
    parser.add_argument(
        "--data-root",
        default=os.environ.get("KEYAVATAR_DATA_ROOT", DEFAULT_DATA_ROOT),
    )
    parser.add_argument("--target-root", default=os.path.join(ROOT, "targets"))
    parser.add_argument("--subjects", default="")
    args = parser.parse_args()

    subject_ids = list_subject_ids(args.target_root, args.subjects)
    if not subject_ids:
        raise SystemExit("no subject ids found")

    for sid in subject_ids:
        lines = rebuild_subject(args.data_root, args.target_root, sid)
        print(f"[OK] rebuilt targets/{sid}")
        for line in lines:
            print(f"  {line}")


if __name__ == "__main__":
    main()
