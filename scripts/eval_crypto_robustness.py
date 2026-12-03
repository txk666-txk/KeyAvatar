#!/usr/bin/env python3
"""Batch unmatched-key robustness evaluation for KeyAvatar experiments.

This script does not train models.  It reuses eval_crypto.py for each finished
pair, then aggregates matched-key recovery and unmatched-key leakage metrics into
paper-ready CSV/JSON/LaTeX summaries.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


PAIR_FIELDNAMES = [
    "pair",
    "source",
    "target",
    "eval_kind",
    "wrong_key_strategy",
    "wrong_repeat_idx",
    "eval_seed",
    "ordinary_wrong_runs",
    "eval_seeds",
    "wrong_key_strategies",
    "near_key_eps",
    "primary_id_net",
    "num_samples",
    "valid_wrong_samples",
    "valid_recovery_samples",
    "id_sim_A_C_mean",
    "id_sim_A_Ahat_mean",
    "id_sim_A_wrong_mean",
    "id_sim_A_wrong_max",
    "key_margin_mean",
    "key_margin_min",
    "wrong_attack_rate",
    "recovery_success_rate",
    "psnr_A_Ahat_mean",
    "ssim_A_Ahat_mean",
    "lpips_A_Ahat_mean",
    "artifact_proxy_A_C_mean",
    "wrong_threshold",
    "ahat_threshold",
    "robust_ok",
    "eval_dir",
]


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run and aggregate unmatched-key robustness evaluation over A->B identity pairs."
    )
    parser.add_argument("--root", default=str(root), help="Project root.")
    parser.add_argument("--pairs-file", required=True, help="Text file with '<source> <target>' pairs.")
    parser.add_argument("--workspace", default=str(root / "workspace"), help="Workspace root.")
    parser.add_argument("--version-prefix", default="keyavatar", help="Experiment version prefix before '_<source>_to_<target>'.")
    parser.add_argument("--config", default=str(root / "configs" / "keyavatar.yaml"), help="KeyAvatar config.")
    parser.add_argument("--checkpoint", default="checkpoint_latest.pth", help="Checkpoint name or absolute path.")
    parser.add_argument("--eval-script", default=str(root / "eval_crypto.py"), help="Path to eval_crypto.py.")
    parser.add_argument(
        "--output-dir",
        default=str(root / "paper" / "results" / "robustness"),
        help="Directory for aggregate robustness tables.",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size passed to eval_crypto.py.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers passed to eval_crypto.py.")
    parser.add_argument(
        "--metric-device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Metric device passed to eval_crypto.py.",
    )
    parser.add_argument(
        "--id-nets",
        "--id_nets",
        default="facenet_vggface2",
        help=(
            "Comma-separated identity evaluators passed to eval_crypto.py, "
            "e.g. facenet_vggface2,facenet_casia,arcface_insightface,adaface_ir50."
        ),
    )
    parser.add_argument(
        "--arcface-onnx-path",
        "--arcface_onnx_path",
        default="",
        help="Optional path to InsightFace ArcFace ONNX, e.g. w600k_r50.onnx.",
    )
    parser.add_argument(
        "--adaface-model-path",
        "--adaface_model_path",
        default="",
        help="Optional path to AdaFace IR50 PyTorch state_dict.",
    )
    parser.add_argument(
        "--primary-id-net",
        default="",
        help="Primary identity evaluator used for robustness pass criteria. Defaults to first --id-nets entry.",
    )
    parser.add_argument(
        "--near-key-eps-list",
        default="",
        help="Comma-separated eps values for near-key perturbation evaluation, e.g. 0.01,0.03,0.05,0.1,0.2.",
    )
    parser.add_argument(
        "--ordinary-wrong-strategies",
        "--wrong-key-strategies",
        default="auto",
        help=(
            "Comma-separated ordinary unmatched-key strategies to evaluate before near-key sweeps. "
            "Useful values include auto,target_shift,random. The near_perturb strategy is reserved "
            "for --near-key-eps-list."
        ),
    )
    parser.add_argument(
        "--ordinary-wrong-repeats",
        type=int,
        default=1,
        help="Number of independent eval repeats for each ordinary unmatched-key strategy and pair.",
    )
    parser.add_argument(
        "--wrong-key-seed-base",
        type=int,
        default=424242,
        help="Base seed used to make ordinary unmatched-key repeats independent and reproducible.",
    )
    parser.add_argument("--fast-dev-run", action="store_true", help="Ask eval_crypto.py to evaluate only a few batches.")
    parser.add_argument("--max-pairs", type=int, default=0, help="Limit number of pairs; 0 means all.")
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Only aggregate existing eval_results; do not run missing evaluations.",
    )
    parser.add_argument("--force", action="store_true", help="Rerun eval_crypto.py even if summary.json already exists.")
    parser.add_argument(
        "--wrong-threshold",
        type=float,
        default=None,
        help="Wrong-key source-ID leakage threshold. Defaults to summary gate_wrong_max or 0.45.",
    )
    parser.add_argument(
        "--ahat-threshold",
        type=float,
        default=None,
        help="Correct-key recovery threshold. Defaults to summary gate_ahat_min or 0.90.",
    )
    parser.add_argument(
        "--max-attack-rate",
        type=float,
        default=0.05,
        help="Robustness pass criterion for unmatched-key attack rate.",
    )
    parser.add_argument(
        "--min-recovery-rate",
        type=float,
        default=0.80,
        help="Robustness pass criterion for correct-key recovery rate.",
    )
    parser.add_argument(
        "--min-key-margin",
        type=float,
        default=0.25,
        help="Robustness pass criterion for mean key margin.",
    )
    parser.add_argument("--latex-max-rows", type=int, default=30, help="Rows to include in LaTeX table.")
    return parser.parse_args()


def read_pairs(path: Path) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split()
        if len(parts) < 2:
            continue
        pairs.append((parts[0], parts[1]))
    return pairs


def parse_csv_list(spec: str) -> List[str]:
    out = []
    for raw in str(spec or "").replace(";", ",").split(","):
        item = raw.strip()
        if item:
            out.append(item)
    return out


def normalize_id_net_name(name: str) -> str:
    out = str(name or "").strip().lower().replace("-", "_")
    if out in {"facenet", "vggface2"}:
        return "facenet_vggface2"
    if out in {"casia", "casia_webface"}:
        return "facenet_casia"
    if out in {"arcface", "insightface", "insightface_arcface", "arcface_r50", "w600k_r50"}:
        return "arcface_insightface"
    if out in {"adaface", "adaface_ir50", "adaface_ir50_ms1mv2", "cvlface_adaface_ir50_ms1mv2"}:
        return "adaface_ir50"
    return out


def parse_id_net_names(spec: str) -> List[str]:
    names = []
    for name in parse_csv_list(spec):
        norm = normalize_id_net_name(name)
        if norm and norm not in names:
            names.append(norm)
    return names or ["facenet_vggface2"]


def parse_eps_list(spec: str) -> List[float]:
    vals = []
    for item in parse_csv_list(spec):
        vals.append(float(item))
    return vals


def eps_tag(eps: float) -> str:
    return f"{eps:.6g}".replace(".", "p").replace("-", "m")


def tag_text(text: str) -> str:
    out = str(text or "default").strip().lower()
    out = out.replace("-", "_").replace(" ", "_")
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in out) or "default"


def stable_int(text: str) -> int:
    value = 0
    for idx, ch in enumerate(str(text)):
        value = (value + (idx + 1) * ord(ch)) % 1000003
    return value


def make_eval_seed(args: argparse.Namespace, src: str, tgt: str, strategy: str, repeat_idx: int, eps: Optional[float] = None) -> int:
    seed = int(args.wrong_key_seed_base)
    seed += 1009 * stable_int(src)
    seed += 9176 * stable_int(tgt)
    seed += 37 * stable_int(strategy)
    seed += int(repeat_idx)
    if eps is not None:
        seed += 10000019 + int(round(float(eps) * 1000000.0))
    return int(seed % (2**31 - 1))


def safe_float(value) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except Exception:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def mean(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not vals:
        return None
    return sum(vals) / len(vals)


def minimum(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return min(vals) if vals else None


def rate(flags: Iterable[bool]) -> Optional[float]:
    vals = list(flags)
    if not vals:
        return None
    return sum(1 for v in vals if v) / len(vals)


def fmt(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def eval_outputs_compatible(summary_path: Path, metrics_path: Path, id_net_names: Sequence[str]) -> Tuple[bool, str]:
    if not summary_path.exists() or not metrics_path.exists():
        return False, "missing summary.json or metrics.csv"
    try:
        with metrics_path.open("r", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
    except Exception as exc:
        return False, f"cannot read metrics header: {exc}"
    header_set = set(header)
    missing = []
    for name in id_net_names:
        for suffix in ["A_C", "A_Ahat", "A_wrong"]:
            col = f"id_{name}_{suffix}"
            if col not in header_set:
                missing.append(col)
    if missing:
        return False, "missing requested identity columns: " + ",".join(missing[:6])
    return True, "ok"


def run_eval(
    args: argparse.Namespace,
    src: str,
    tgt: str,
    config_path: Path,
    version: str,
    eval_tag: str,
    wrong_key_strategy: Optional[str] = None,
    near_key_eps: Optional[float] = None,
    eval_seed: Optional[int] = None,
) -> None:
    root = Path(args.root)
    cmd = [
        sys.executable,
        str(Path(args.eval_script)),
        "--config_path",
        str(config_path),
        "--source_id",
        src,
        "--target_id",
        tgt,
        "--workspace",
        str(Path(args.workspace)),
        "--version",
        version,
        "--checkpoint",
        args.checkpoint,
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--metric_device",
        args.metric_device,
        "--id_nets",
        args.id_nets,
        "--eval_tag",
        eval_tag,
    ]
    if args.arcface_onnx_path:
        cmd.extend(["--arcface_onnx_path", args.arcface_onnx_path])
    if args.adaface_model_path:
        cmd.extend(["--adaface_model_path", args.adaface_model_path])
    if wrong_key_strategy:
        cmd.extend(["--wrong_key_strategy", wrong_key_strategy])
    if near_key_eps is not None:
        cmd.extend(["--near_key_eps", str(near_key_eps)])
    if eval_seed is not None:
        cmd.extend(["--eval_seed", str(int(eval_seed))])
    if args.fast_dev_run:
        cmd.append("--fast_dev_run")
    print(f"[RUN] {src}->{tgt}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(root), check=True)


def aggregate_pair(
    src: str,
    tgt: str,
    eval_dir: Path,
    summary: Dict,
    args: argparse.Namespace,
    id_net_names: Optional[Sequence[str]] = None,
    primary_id_net: Optional[str] = None,
    eps: Optional[float] = None,
    eval_kind: str = "ordinary",
    wrong_key_strategy: Optional[str] = None,
    wrong_repeat_idx: Optional[int] = None,
) -> Dict[str, object]:
    metrics_path = eval_dir / "metrics.csv"
    rows = load_csv_rows(metrics_path)
    if not rows:
        raise RuntimeError(f"No metric rows found in {metrics_path}")

    wrong_threshold = args.wrong_threshold
    if wrong_threshold is None:
        wrong_threshold = safe_float(summary.get("gate_wrong_max")) or 0.45
    ahat_threshold = args.ahat_threshold
    if ahat_threshold is None:
        ahat_threshold = safe_float(summary.get("gate_ahat_min")) or 0.90

    id_net_names = list(id_net_names or [])
    primary_id_net = primary_id_net or (id_net_names[0] if id_net_names else "")
    primary_cols = {
        "A_C": f"id_{primary_id_net}_A_C" if primary_id_net else "id_sim_A_C",
        "A_Ahat": f"id_{primary_id_net}_A_Ahat" if primary_id_net else "id_sim_A_Ahat",
        "A_wrong": f"id_{primary_id_net}_A_wrong" if primary_id_net else "id_sim_A_wrong",
    }
    if primary_cols["A_C"] not in rows[0]:
        primary_cols = {
            "A_C": "id_sim_A_C",
            "A_Ahat": "id_sim_A_Ahat",
            "A_wrong": "id_sim_A_wrong",
        }

    id_ac = [safe_float(r.get(primary_cols["A_C"])) for r in rows]
    id_ahat = [safe_float(r.get(primary_cols["A_Ahat"])) for r in rows]
    id_wrong = [safe_float(r.get(primary_cols["A_wrong"])) for r in rows]
    psnr = [safe_float(r.get("psnr_A_Ahat")) for r in rows]
    ssim = [safe_float(r.get("ssim_A_Ahat")) for r in rows]
    lpips = [safe_float(r.get("lpips_A_Ahat")) for r in rows]
    artifact = [safe_float(r.get("artifact_proxy_A_C")) for r in rows]

    margins: List[Optional[float]] = []
    wrong_attacks: List[bool] = []
    recovery_flags: List[bool] = []
    valid_wrong = 0
    valid_recovery = 0
    for a_hat, wrong in zip(id_ahat, id_wrong):
        if a_hat is not None and wrong is not None:
            margins.append(a_hat - wrong)
        if wrong is not None:
            valid_wrong += 1
            wrong_attacks.append(wrong > wrong_threshold)
        if a_hat is not None:
            valid_recovery += 1
            recovery_flags.append(a_hat >= ahat_threshold)

    recovery_rate = rate(recovery_flags)
    attack_rate = rate(wrong_attacks)
    key_margin_mean = mean(margins)
    robust_ok = (
        recovery_rate is not None
        and attack_rate is not None
        and key_margin_mean is not None
        and recovery_rate >= args.min_recovery_rate
        and attack_rate <= args.max_attack_rate
        and key_margin_mean >= args.min_key_margin
    )

    out = {
        "pair": f"{src}_to_{tgt}",
        "source": src,
        "target": tgt,
        "eval_kind": eval_kind,
        "wrong_key_strategy": wrong_key_strategy or "",
        "wrong_repeat_idx": wrong_repeat_idx,
        "eval_seed": summary.get("eval_seed", ""),
        "ordinary_wrong_runs": "",
        "eval_seeds": "",
        "wrong_key_strategies": wrong_key_strategy or "",
        "near_key_eps": eps,
        "primary_id_net": primary_id_net or summary.get("primary_id_net", ""),
        "num_samples": len(rows),
        "valid_wrong_samples": valid_wrong,
        "valid_recovery_samples": valid_recovery,
        "id_sim_A_C_mean": mean(id_ac),
        "id_sim_A_Ahat_mean": mean(id_ahat),
        "id_sim_A_wrong_mean": mean(id_wrong),
        "id_sim_A_wrong_max": max([v for v in id_wrong if v is not None], default=None),
        "key_margin_mean": key_margin_mean,
        "key_margin_min": minimum(margins),
        "wrong_attack_rate": attack_rate,
        "recovery_success_rate": recovery_rate,
        "psnr_A_Ahat_mean": mean(psnr),
        "ssim_A_Ahat_mean": mean(ssim),
        "lpips_A_Ahat_mean": mean(lpips),
        "artifact_proxy_A_C_mean": mean(artifact),
        "wrong_threshold": wrong_threshold,
        "ahat_threshold": ahat_threshold,
        "robust_ok": int(robust_ok),
        "eval_dir": str(eval_dir),
    }
    for name in id_net_names:
        cols = {
            "A_C": f"id_{name}_A_C",
            "A_Ahat": f"id_{name}_A_Ahat",
            "A_wrong": f"id_{name}_A_wrong",
        }
        if cols["A_C"] not in rows[0]:
            continue
        ac_vals = [safe_float(r.get(cols["A_C"])) for r in rows]
        ahat_vals = [safe_float(r.get(cols["A_Ahat"])) for r in rows]
        wrong_vals = [safe_float(r.get(cols["A_wrong"])) for r in rows]
        margins_net = [
            a - w for a, w in zip(ahat_vals, wrong_vals)
            if a is not None and w is not None
        ]
        out[f"id_{name}_A_C_mean"] = mean(ac_vals)
        out[f"id_{name}_A_Ahat_mean"] = mean(ahat_vals)
        out[f"id_{name}_A_wrong_mean"] = mean(wrong_vals)
        out[f"key_margin_{name}_mean"] = mean(margins_net)
    return out


def summarize_ordinary_runs(rows: Sequence[Dict[str, object]], args: argparse.Namespace) -> List[Dict[str, object]]:
    """Collapse repeated ordinary unmatched-key runs into one paper-ready row per pair."""
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["pair"]), []).append(row)

    pair_rows: List[Dict[str, object]] = []
    weighted_keys = [
        "id_sim_A_C_mean",
        "id_sim_A_Ahat_mean",
        "id_sim_A_wrong_mean",
        "key_margin_mean",
        "wrong_attack_rate",
        "recovery_success_rate",
        "psnr_A_Ahat_mean",
        "ssim_A_Ahat_mean",
        "lpips_A_Ahat_mean",
        "artifact_proxy_A_C_mean",
    ]
    for pair in sorted(grouped):
        group = grouped[pair]
        first = group[0]
        total = sum(int(r.get("num_samples", 0) or 0) for r in group)
        out: Dict[str, object] = {
            "pair": pair,
            "source": first.get("source", ""),
            "target": first.get("target", ""),
            "eval_kind": "ordinary_summary",
            "wrong_key_strategy": "multi" if len({str(r.get("wrong_key_strategy", "")) for r in group}) > 1 else first.get("wrong_key_strategy", ""),
            "wrong_repeat_idx": "",
            "eval_seed": "",
            "ordinary_wrong_runs": len(group),
            "eval_seeds": ",".join(str(r.get("eval_seed", "")) for r in group if r.get("eval_seed", "") != ""),
            "wrong_key_strategies": ",".join(sorted({str(r.get("wrong_key_strategy", "")) for r in group if r.get("wrong_key_strategy", "")})),
            "near_key_eps": "",
            "primary_id_net": first.get("primary_id_net", ""),
            "num_samples": total,
            "valid_wrong_samples": sum(int(r.get("valid_wrong_samples", 0) or 0) for r in group),
            "valid_recovery_samples": sum(int(r.get("valid_recovery_samples", 0) or 0) for r in group),
            "id_sim_A_wrong_max": max(
                [v for v in (safe_float(r.get("id_sim_A_wrong_max")) for r in group) if v is not None],
                default=None,
            ),
            "key_margin_min": minimum(safe_float(r.get("key_margin_min")) for r in group),
            "wrong_threshold": first.get("wrong_threshold", ""),
            "ahat_threshold": first.get("ahat_threshold", ""),
            "eval_dir": ";".join(str(r.get("eval_dir", "")) for r in group),
        }
        for key in weighted_keys:
            num = 0.0
            den = 0
            for row in group:
                value = safe_float(row.get(key))
                n = int(row.get("num_samples", 0) or 0)
                if value is None or n <= 0:
                    continue
                num += value * n
                den += n
            out[key] = num / den if den > 0 else None

        recovery_rate = safe_float(out.get("recovery_success_rate"))
        attack_rate = safe_float(out.get("wrong_attack_rate"))
        key_margin_mean = safe_float(out.get("key_margin_mean"))
        robust_ok = (
            recovery_rate is not None
            and attack_rate is not None
            and key_margin_mean is not None
            and recovery_rate >= args.min_recovery_rate
            and attack_rate <= args.max_attack_rate
            and key_margin_mean >= args.min_key_margin
        )
        out["robust_ok"] = int(robust_ok)


        extra_keys = sorted({
            k for row in group for k in row.keys()
            if k.startswith("id_") or k.startswith("key_margin_")
        })
        for key in extra_keys:
            if key in out:
                continue
            num = 0.0
            den = 0
            for row in group:
                value = safe_float(row.get(key))
                n = int(row.get("num_samples", 0) or 0)
                if value is None or n <= 0:
                    continue
                num += value * n
                den += n
            if den > 0:
                out[key] = num / den

        pair_rows.append(out)
    return pair_rows


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    fieldnames = list(PAIR_FIELDNAMES)
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def weighted_global(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    total = sum(int(r.get("num_samples", 0) or 0) for r in rows)
    out: Dict[str, object] = {"num_pairs": len(rows), "num_samples": total}
    metric_keys = [
        "id_sim_A_C_mean",
        "id_sim_A_Ahat_mean",
        "id_sim_A_wrong_mean",
        "key_margin_mean",
        "wrong_attack_rate",
        "recovery_success_rate",
        "psnr_A_Ahat_mean",
        "ssim_A_Ahat_mean",
        "lpips_A_Ahat_mean",
        "artifact_proxy_A_C_mean",
    ]
    for key in metric_keys:
        num = 0.0
        den = 0
        for row in rows:
            value = safe_float(row.get(key))
            n = int(row.get("num_samples", 0) or 0)
            if value is None or n <= 0:
                continue
            num += value * n
            den += n
        out[key] = num / den if den > 0 else None
    out["robust_ok_pairs"] = sum(int(r.get("robust_ok", 0) or 0) for r in rows)
    out["robust_ok_pair_rate"] = out["robust_ok_pairs"] / len(rows) if rows else None
    return out


def latex_escape(text: str) -> str:
    return text.replace("_", "\\_")


def write_latex_table(path: Path, rows: Sequence[Dict[str, object]], max_rows: int) -> None:
    lines = [
        "% Auto-generated by scripts/eval_crypto_robustness.py",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Pair & Runs & $\\mathrm{ID}(\\hat{A},A)\\uparrow$ & "
        "$\\mathrm{ID}(W,A)\\downarrow$ & Max $\\mathrm{ID}(W,A)\\downarrow$ & "
        "Margin$\\uparrow$ & Attack$\\downarrow$ & PSNR$\\uparrow$ \\\\",
        "\\midrule",
    ]
    for row in rows[:max_rows]:
        lines.append(
            f"{latex_escape(str(row['pair']))} & "
            f"{row.get('ordinary_wrong_runs', '')} & "
            f"{fmt(safe_float(row.get('id_sim_A_Ahat_mean')), 3)} & "
            f"{fmt(safe_float(row.get('id_sim_A_wrong_mean')), 3)} & "
            f"{fmt(safe_float(row.get('id_sim_A_wrong_max')), 3)} & "
            f"{fmt(safe_float(row.get('key_margin_mean')), 3)} & "
            f"{fmt(safe_float(row.get('wrong_attack_rate')), 3)} & "
            f"{fmt(safe_float(row.get('psnr_A_Ahat_mean')), 2)} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    path.write_text("\n".join(lines))


def write_latex_near_key_table(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    lines = [
        "% Auto-generated by scripts/eval_crypto_robustness.py",
        "\\begin{tabular}{ccccc}",
        "\\toprule",
        "$\\epsilon$ & $\\mathrm{ID}(W_\\epsilon,A)\\downarrow$ & Margin$\\uparrow$ & Attack$\\downarrow$ & PSNR$\\uparrow$ \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{fmt(safe_float(row.get('near_key_eps')), 3)} & "
            f"{fmt(safe_float(row.get('id_sim_A_wrong_mean')), 3)} & "
            f"{fmt(safe_float(row.get('key_margin_mean')), 3)} & "
            f"{fmt(safe_float(row.get('wrong_attack_rate')), 3)} & "
            f"{fmt(safe_float(row.get('psnr_A_Ahat_mean')), 2)} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    path.write_text("\n".join(lines))


def write_markdown(path: Path, global_summary: Dict[str, object], rows: Sequence[Dict[str, object]]) -> None:
    lines = [
        "# Unmatched-Key Robustness Summary",
        "",
        "This file is auto-generated by `scripts/eval_crypto_robustness.py`.",
        "",
        "## Global",
        "",
    ]
    for key, value in global_summary.items():
        lines.append(f"- `{key}`: {fmt(value, 6) if isinstance(value, float) else value}")
    lines.extend(["", "## Pair-Level Results", ""])
    lines.append(
        "| Pair | ID(C,A) | ID(Ahat,A) | ID(W,A) | Margin | Attack | Recovery | PSNR | OK |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        lines.append(
            f"| {row['pair']} | "
            f"{fmt(safe_float(row.get('id_sim_A_C_mean')), 3)} | "
            f"{fmt(safe_float(row.get('id_sim_A_Ahat_mean')), 3)} | "
            f"{fmt(safe_float(row.get('id_sim_A_wrong_mean')), 3)} | "
            f"{fmt(safe_float(row.get('key_margin_mean')), 3)} | "
            f"{fmt(safe_float(row.get('wrong_attack_rate')), 3)} | "
            f"{fmt(safe_float(row.get('recovery_success_rate')), 3)} | "
            f"{fmt(safe_float(row.get('psnr_A_Ahat_mean')), 2)} | "
            f"{row.get('robust_ok', 0)} |"
        )
    lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    workspace = Path(args.workspace).resolve()
    config_path = Path(args.config).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = read_pairs(Path(args.pairs_file))
    if args.max_pairs and args.max_pairs > 0:
        pairs = pairs[: args.max_pairs]
    if not pairs:
        raise RuntimeError(f"No pairs found in {args.pairs_file}")
    id_net_names = parse_id_net_names(args.id_nets)
    primary_id_net = normalize_id_net_name(args.primary_id_net) if args.primary_id_net else id_net_names[0]
    near_key_eps = parse_eps_list(args.near_key_eps_list)
    ordinary_wrong_strategies = parse_csv_list(args.ordinary_wrong_strategies) or ["auto"]
    ordinary_wrong_strategies = [
        s for s in ordinary_wrong_strategies
        if tag_text(s) not in {"near_perturb", "near_key", "key_perturb"}
    ] or ["auto"]
    ordinary_wrong_repeats = max(1, int(args.ordinary_wrong_repeats or 1))
    multi_ordinary = not (
        ordinary_wrong_repeats == 1
        and len(ordinary_wrong_strategies) == 1
        and tag_text(ordinary_wrong_strategies[0]) == "auto"
    )

    ordinary_run_rows: List[Dict[str, object]] = []
    near_rows: List[Dict[str, object]] = []
    skipped: List[Dict[str, str]] = []

    for idx, (src, tgt) in enumerate(pairs, 1):
        version = f"{args.version_prefix}_{src}_to_{tgt}"
        local_workspace = workspace / version
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.is_absolute():
            ckpt_path = local_workspace / args.checkpoint

        print(f"\n========== [{idx}/{len(pairs)}] {src} -> {tgt} ==========", flush=True)
        if not config_path.exists():
            msg = f"missing config: {config_path}"
            print(f"[SKIP] {msg}", flush=True)
            skipped.append({"pair": f"{src}_to_{tgt}", "reason": msg})
            continue
        if not ckpt_path.exists():
            msg = f"missing checkpoint: {ckpt_path}"
            print(f"[SKIP] {msg}", flush=True)
            skipped.append({"pair": f"{src}_to_{tgt}", "reason": msg})
            continue

        for strategy in ordinary_wrong_strategies:
            strategy_tag = tag_text(strategy)
            for repeat_idx in range(ordinary_wrong_repeats):
                if multi_ordinary:
                    eval_tag = f"eval_results_wrong_{strategy_tag}_r{repeat_idx + 1:02d}"
                    wrong_key_strategy = strategy
                else:
                    eval_tag = "eval_results"
                    wrong_key_strategy = None
                eval_dir = local_workspace / eval_tag
                summary_path = eval_dir / "summary.json"
                metrics_path = eval_dir / "metrics.csv"
                eval_seed = make_eval_seed(args, src, tgt, strategy, repeat_idx + 1)

                compatible, compat_reason = eval_outputs_compatible(summary_path, metrics_path, id_net_names)
                need_eval = args.force or (not compatible)
                if need_eval and args.aggregate_only:
                    msg = (
                        f"missing/incompatible ordinary unmatched-key eval strategy={strategy} "
                        f"repeat={repeat_idx + 1}: {eval_dir} ({compat_reason})"
                    )
                    print(f"[SKIP] {msg}", flush=True)
                    skipped.append({"pair": f"{src}_to_{tgt}", "reason": msg})
                    continue
                if need_eval:
                    if summary_path.exists() or metrics_path.exists():
                        print(
                            f"[INFO] Rerunning incompatible ordinary unmatched-key eval "
                            f"strategy={strategy} repeat={repeat_idx + 1}: {compat_reason}",
                            flush=True,
                        )
                    run_eval(
                        args,
                        src,
                        tgt,
                        config_path,
                        version,
                        eval_tag=eval_tag,
                        wrong_key_strategy=wrong_key_strategy,
                        eval_seed=eval_seed,
                    )
                else:
                    print(
                        f"[INFO] Reusing ordinary unmatched-key eval strategy={strategy} "
                        f"repeat={repeat_idx + 1}: {eval_dir}",
                        flush=True,
                    )

                if not summary_path.exists() or not metrics_path.exists():
                    msg = f"ordinary unmatched-key eval did not produce summary/metrics strategy={strategy} repeat={repeat_idx + 1}: {eval_dir}"
                    print(f"[SKIP] {msg}", flush=True)
                    skipped.append({"pair": f"{src}_to_{tgt}", "reason": msg})
                    continue
                with summary_path.open("r") as f:
                    summary = json.load(f)
                try:
                    row = aggregate_pair(
                        src,
                        tgt,
                        eval_dir,
                        summary,
                        args,
                        id_net_names=id_net_names,
                        primary_id_net=primary_id_net,
                        eval_kind="ordinary",
                        wrong_key_strategy=strategy,
                        wrong_repeat_idx=repeat_idx + 1,
                    )
                except Exception as exc:
                    msg = f"failed to aggregate ordinary unmatched-key eval strategy={strategy} repeat={repeat_idx + 1}: {eval_dir}: {exc}"
                    print(f"[SKIP] {msg}", flush=True)
                    skipped.append({"pair": f"{src}_to_{tgt}", "reason": msg})
                    continue
                ordinary_run_rows.append(row)
                print(
                    "[ORD] "
                    f"strategy={strategy} repeat={repeat_idx + 1} "
                    f"ID(Ahat,A)={fmt(safe_float(row.get('id_sim_A_Ahat_mean')), 4)} "
                    f"ID(W,A)={fmt(safe_float(row.get('id_sim_A_wrong_mean')), 4)} "
                    f"margin={fmt(safe_float(row.get('key_margin_mean')), 4)} "
                    f"attack={fmt(safe_float(row.get('wrong_attack_rate')), 4)}",
                    flush=True,
                )

        for eps in near_key_eps:
            near_eval_tag = f"eval_results_nearkey_eps{eps_tag(eps)}"
            near_eval_dir = local_workspace / near_eval_tag
            near_summary_path = near_eval_dir / "summary.json"
            near_metrics_path = near_eval_dir / "metrics.csv"
            near_eval_seed = make_eval_seed(args, src, tgt, "near_perturb", 1, eps=eps)
            near_compatible, near_compat_reason = eval_outputs_compatible(
                near_summary_path,
                near_metrics_path,
                id_net_names,
            )
            near_need_eval = args.force or (not near_compatible)
            if near_need_eval and args.aggregate_only:
                msg = f"missing/incompatible near-key eval results eps={eps}: {near_eval_dir} ({near_compat_reason})"
                print(f"[SKIP] {msg}", flush=True)
                skipped.append({"pair": f"{src}_to_{tgt}", "reason": msg})
                continue
            if near_need_eval:
                if near_summary_path.exists() or near_metrics_path.exists():
                    print(
                        f"[INFO] Rerunning incompatible near-key eval eps={eps}: {near_compat_reason}",
                        flush=True,
                    )
                run_eval(
                    args,
                    src,
                    tgt,
                    config_path,
                    version,
                    eval_tag=near_eval_tag,
                    wrong_key_strategy="near_perturb",
                    near_key_eps=eps,
                    eval_seed=near_eval_seed,
                )
            else:
                print(f"[INFO] Reusing existing near-key eval eps={eps}: {near_eval_dir}", flush=True)
            if not near_summary_path.exists() or not near_metrics_path.exists():
                msg = f"near-key eval did not produce summary/metrics eps={eps}: {near_eval_dir}"
                print(f"[SKIP] {msg}", flush=True)
                skipped.append({"pair": f"{src}_to_{tgt}", "reason": msg})
                continue
            with near_summary_path.open("r") as f:
                near_summary = json.load(f)
            try:
                near_row = aggregate_pair(
                    src,
                    tgt,
                    near_eval_dir,
                    near_summary,
                    args,
                    id_net_names=id_net_names,
                    primary_id_net=primary_id_net,
                    eps=eps,
                    eval_kind="near_key",
                    wrong_key_strategy="near_perturb",
                )
            except Exception as exc:
                msg = f"failed to aggregate near-key eval eps={eps}: {near_eval_dir}: {exc}"
                print(f"[SKIP] {msg}", flush=True)
                skipped.append({"pair": f"{src}_to_{tgt}", "reason": msg})
                continue
            near_rows.append(near_row)
            print(
                "[NEAR] "
                f"eps={eps:g} "
                f"ID(W,A)={fmt(safe_float(near_row.get('id_sim_A_wrong_mean')), 4)} "
                f"margin={fmt(safe_float(near_row.get('key_margin_mean')), 4)} "
                f"attack={fmt(safe_float(near_row.get('wrong_attack_rate')), 4)}",
                flush=True,
            )

    ordinary_run_rows.sort(key=lambda r: (str(r["pair"]), str(r.get("wrong_key_strategy", "")), int(r.get("wrong_repeat_idx", 0) or 0)))
    pair_rows = summarize_ordinary_runs(ordinary_run_rows, args)
    pair_rows.sort(key=lambda r: str(r["pair"]))
    global_summary = weighted_global(pair_rows)
    global_summary["skipped"] = skipped
    global_summary["version_prefix"] = args.version_prefix
    global_summary["pairs_file"] = str(Path(args.pairs_file).resolve())
    global_summary["wrong_threshold_override"] = args.wrong_threshold
    global_summary["ahat_threshold_override"] = args.ahat_threshold
    global_summary["id_nets_requested"] = id_net_names
    global_summary["primary_id_net"] = primary_id_net
    global_summary["ordinary_wrong_strategies"] = ordinary_wrong_strategies
    global_summary["ordinary_wrong_repeats"] = ordinary_wrong_repeats
    global_summary["ordinary_wrong_run_count"] = len(ordinary_run_rows)
    global_summary["near_key_eps_list"] = near_key_eps
    global_summary["arcface_onnx_path"] = args.arcface_onnx_path
    global_summary["adaface_model_path"] = args.adaface_model_path

    write_csv(output_dir / "ordinary_wrong_runs.csv", ordinary_run_rows)
    write_csv(output_dir / "robustness_pairs.csv", pair_rows)
    with (output_dir / "robustness_summary.json").open("w") as f:
        json.dump(global_summary, f, indent=2, sort_keys=True)
    with (output_dir / "robustness_skipped.json").open("w") as f:
        json.dump(skipped, f, indent=2, sort_keys=True)
    write_latex_table(output_dir / "robustness_table.tex", pair_rows, args.latex_max_rows)
    write_markdown(output_dir / "robustness_summary.md", global_summary, pair_rows)

    if near_rows:
        near_rows.sort(key=lambda r: (str(r["pair"]), float(r.get("near_key_eps") or 0.0)))
        write_csv(output_dir / "near_key_pairs.csv", near_rows)
        near_by_eps = []
        for eps in sorted({float(r.get("near_key_eps") or 0.0) for r in near_rows}):
            rows_eps = [r for r in near_rows if float(r.get("near_key_eps") or 0.0) == eps]
            eps_summary = weighted_global(rows_eps)
            eps_summary["near_key_eps"] = eps
            near_by_eps.append(eps_summary)
        write_csv(output_dir / "near_key_summary.csv", near_by_eps)
        with (output_dir / "near_key_summary.json").open("w") as f:
            json.dump(near_by_eps, f, indent=2, sort_keys=True)
        write_latex_near_key_table(output_dir / "near_key_table.tex", near_by_eps)

    print("\n========== Robustness Aggregate ==========", flush=True)
    print(json.dumps(global_summary, indent=2, sort_keys=True), flush=True)
    print(f"[DONE] Pair CSV: {output_dir / 'robustness_pairs.csv'}", flush=True)
    print(f"[DONE] Summary : {output_dir / 'robustness_summary.json'}", flush=True)
    print(f"[DONE] LaTeX   : {output_dir / 'robustness_table.tex'}", flush=True)
    if near_rows:
        print(f"[DONE] Near-key CSV: {output_dir / 'near_key_pairs.csv'}", flush=True)
        print(f"[DONE] Near-key summary: {output_dir / 'near_key_summary.csv'}", flush=True)
    if skipped:
        print(f"[WARN] Skipped {len(skipped)} pairs. See {output_dir / 'robustness_skipped.json'}", flush=True)


if __name__ == "__main__":
    main()
