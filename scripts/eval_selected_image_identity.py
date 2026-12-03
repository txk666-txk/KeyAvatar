#!/usr/bin/env python3
"""Quick identity check on already exported qualitative result images.

This script is intentionally image-only: it does not load the avatar renderer or
run any training/evaluation split. It is useful as a fast cross-recognizer smoke
test before launching full robustness evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluate identity similarities on selected exported result images.")
    parser.add_argument("--root", default=str(root), help="Project root.")
    parser.add_argument(
        "--selected-csv",
        default=str(root / "paper" / "results" / "main_experiment" / "selected_qualitative_pairs.csv"),
        help="CSV with pair, iteration, directory columns.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(root / "paper" / "results" / "robustness_selected10_quick"),
        help="Output directory for quick identity CSV/JSON.",
    )
    parser.add_argument(
        "--metric-device",
        default="cuda",
        choices=["cpu", "cuda"],
        help="Device for PyTorch identity evaluators.",
    )
    parser.add_argument(
        "--id-nets",
        "--id_nets",
        default="facenet_vggface2,arcface_insightface,adaface_ir50",
        help="Comma-separated identity evaluators.",
    )
    parser.add_argument("--arcface-onnx-path", "--arcface_onnx_path", default="", help="InsightFace ArcFace ONNX path.")
    parser.add_argument("--adaface-model-path", "--adaface_model_path", default="", help="AdaFace IR50 model.pt path.")
    return parser.parse_args()


def find_one(directory: Path, prefix: str) -> Path:
    matches = sorted(directory.glob(f"{prefix}*.png")) + sorted(directory.glob(f"{prefix}*.jpg"))
    if not matches:
        raise FileNotFoundError(f"Cannot find {prefix} image in {directory}")
    return matches[0]


def load_rgb_tensor(path: Path) -> torch.Tensor:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ten = torch.from_numpy(img).float() / 255.0
    return ten.permute(2, 0, 1).unsqueeze(0).contiguous()


def mean(values):
    vals = [float(v) for v in values]
    return sum(vals) / len(vals) if vals else None


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    import sys

    sys.path.insert(0, str(root))
    from eval_crypto import build_logger, load_identity_models, parse_id_net_names

    metric_device = torch.device(args.metric_device if args.metric_device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu"))
    logger = build_logger()
    id_net_names = parse_id_net_names(args.id_nets)
    models = load_identity_models(
        id_net_names,
        metric_device=metric_device,
        logger=logger,
        arcface_onnx_path=args.arcface_onnx_path,
        adaface_model_path=args.adaface_model_path,
    )
    if not models:
        raise RuntimeError("No identity models loaded.")

    rows = []
    with Path(args.selected_csv).open("r", newline="") as f:
        for selected in csv.DictReader(f):
            pair = selected["pair"]
            directory = Path(selected["directory"])
            iteration = selected.get("iteration", "")
            paths = {
                "A": find_one(directory, "gt_A"),
                "C": find_one(directory, "encrypt_C"),
                "Ahat": find_one(directory, "decrypt_Ahat"),
                "Wrong": find_one(directory, "decrypt_wrong"),
            }
            tensors = {name: load_rgb_tensor(path) for name, path in paths.items()}
            row = {"pair": pair, "iteration": iteration, "directory": str(directory)}
            with torch.no_grad():
                for name, model in models.items():
                    emb = {}
                    for key, img in tensors.items():
                        emb[key] = model(F.interpolate(img.to(metric_device), size=(160, 160), mode="bilinear", align_corners=False))
                    ac = F.cosine_similarity(emb["A"], emb["C"]).mean().item()
                    aa = F.cosine_similarity(emb["A"], emb["Ahat"]).mean().item()
                    aw = F.cosine_similarity(emb["A"], emb["Wrong"]).mean().item()
                    row[f"id_{name}_A_C"] = ac
                    row[f"id_{name}_A_Ahat"] = aa
                    row[f"id_{name}_A_wrong"] = aw
                    row[f"margin_{name}"] = aa - aw
            rows.append(row)
            print(
                f"[{pair}] "
                + " ".join(
                    f"{name}: C={row[f'id_{name}_A_C']:.3f} "
                    f"Ahat={row[f'id_{name}_A_Ahat']:.3f} "
                    f"W={row[f'id_{name}_A_wrong']:.3f}"
                    for name in models.keys()
                ),
                flush=True,
            )

    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with (output_dir / "selected10_identity_quick.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {"num_pairs": len(rows), "id_nets_loaded": list(models.keys())}
    for name in models.keys():
        for suffix in ["A_C", "A_Ahat", "A_wrong"]:
            key = f"id_{name}_{suffix}"
            summary[f"{key}_mean"] = mean(row[key] for row in rows if key in row)
        mkey = f"margin_{name}"
        summary[f"{mkey}_mean"] = mean(row[mkey] for row in rows if mkey in row)
    with (output_dir / "selected10_identity_quick_summary.json").open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"[DONE] CSV: {output_dir / 'selected10_identity_quick.csv'}", flush=True)
    print(f"[DONE] Summary: {output_dir / 'selected10_identity_quick_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
