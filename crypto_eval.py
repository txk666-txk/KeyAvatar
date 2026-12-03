#!/usr/bin/env python3
import argparse
import json
import os
import re
from glob import glob

import cv2
import numpy as np
import torch

from eval.arcface_wrapper import ArcFaceWrapper


def _find_latest_it_dir(log_dir, it=None):
    if it is not None:
        return os.path.join(log_dir, f"it{it}")

    if any(os.path.isfile(os.path.join(log_dir, f)) for f in os.listdir(log_dir)):
        return log_dir

    it_dirs = []
    for d in os.listdir(log_dir):
        m = re.match(r"it(\\d+)$", d)
        if m and os.path.isdir(os.path.join(log_dir, d)):
            it_dirs.append((int(m.group(1)), d))
    if not it_dirs:
        raise FileNotFoundError(f"No itXXXX folders found in {log_dir}")
    it_dirs.sort()
    return os.path.join(log_dir, it_dirs[-1][1])


def _find_file(prefix, log_dir):
    cand = glob(os.path.join(log_dir, f"{prefix}*.png"))
    if not cand:
        return None

    cand.sort()
    return cand[-1]


def _load_img(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return img


def _face_box(img_rgb):

    mask = (img_rgb < 0.98).any(axis=2)
    if mask.sum() < 50:
        h, w = img_rgb.shape[:2]
        cy, cx = h // 2, w // 2
        box = int(min(h, w) * 0.4)
        y0, y1 = max(0, cy - box), min(h, cy + box)
        x0, x1 = max(0, cx - box), min(w, cx + box)
    else:
        ys, xs = np.where(mask)
        y0, y1 = ys.min(), ys.max()
        x0, x1 = xs.min(), xs.max()

        h = y1 - y0 + 1
        w = x1 - x0 + 1
        pad = int(max(h, w) * 0.15)
        y0, y1 = max(0, y0 - pad), min(img_rgb.shape[0] - 1, y1 + pad)
        x0, x1 = max(0, x0 - pad), min(img_rgb.shape[1] - 1, x1 + pad)
    return int(y0), int(y1), int(x0), int(x1)


def _crop_box(img_rgb, box, out_size=160):
    y0, y1, x0, x1 = box
    crop = img_rgb[y0:y1, x0:x1]
    crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    return crop


def _crop_face(img_rgb, out_size=160):
    return _crop_box(img_rgb, _face_box(img_rgb), out_size=out_size)


def _to_tensor(img_rgb, device):
    t = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", required=True, help="Path to log dir (itXXXX folder or parent log)")
    ap.add_argument("--it", type=int, default=None, help="Specific iteration id (e.g., 37600)")
    ap.add_argument("--b_image", default=None, help="Path to B image (RGB) for mid/sim")
    ap.add_argument("--alpha", type=float, default=0.6, help="Mid alpha for sim_C_mid")
    ap.add_argument("--device", default="cuda", help="cuda or cpu")
    ap.add_argument("--out_json", default=None, help="Save metrics to json")
    args = ap.parse_args()

    log_dir = _find_latest_it_dir(args.log_dir, args.it)
    paths = {
        "gt": _find_file("gt_A_it", log_dir),
        "enc": _find_file("encrypt_C_it", log_dir),
        "dec": _find_file("decrypt_Ahat_it", log_dir),
        "wrong": _find_file("decrypt_wrong_it", log_dir),
    }
    for k, v in paths.items():
        if v is None:
            raise FileNotFoundError(f"Missing {k} image in {log_dir}")

    img_A = _load_img(paths["gt"])
    img_C = _load_img(paths["enc"])
    img_Ahat = _load_img(paths["dec"])
    img_wrong = _load_img(paths["wrong"])
    img_B = _load_img(args.b_image) if args.b_image else None

    device = args.device
    arc = ArcFaceWrapper(device=device)
    metrics = {}


    A_box = _face_box(img_A)
    Ahat_box = _face_box(img_Ahat)
    A_crop = _to_tensor(_crop_box(img_A, A_box), device)
    C_crop = _to_tensor(_crop_face(img_C), device)
    Ahat_crop = _to_tensor(_crop_box(img_Ahat, A_box), device)
    Ahat_crop_raw = _to_tensor(_crop_box(img_Ahat, Ahat_box), device)
    wrong_crop = _to_tensor(_crop_face(img_wrong), device)

    emb_A = arc.get_emb(A_crop)
    emb_C = arc.get_emb(C_crop)
    emb_Ahat = arc.get_emb(Ahat_crop)
    emb_Ahat_raw = arc.get_emb(Ahat_crop_raw)
    emb_wrong = arc.get_emb(wrong_crop)

    if emb_A is not None and emb_C is not None:
        metrics["arc_sim_A_C"] = float(arc.compute_sim(emb_A, emb_C).mean().item())
    if emb_A is not None and emb_Ahat is not None:
        metrics["arc_sim_A_Ahat"] = float(arc.compute_sim(emb_A, emb_Ahat).mean().item())
    if emb_A is not None and emb_Ahat_raw is not None:
        metrics["arc_sim_A_Ahat_raw"] = float(arc.compute_sim(emb_A, emb_Ahat_raw).mean().item())
    if "arc_sim_A_Ahat" in metrics and "arc_sim_A_Ahat_raw" in metrics:
        metrics["arc_sim_A_Ahat_crop_gap"] = metrics["arc_sim_A_Ahat"] - metrics["arc_sim_A_Ahat_raw"]
    if emb_A is not None and emb_wrong is not None:
        metrics["arc_sim_A_wrong"] = float(arc.compute_sim(emb_A, emb_wrong).mean().item())
    if emb_Ahat is not None and emb_wrong is not None:
        metrics["arc_sim_wrong_Ahat"] = float(arc.compute_sim(emb_Ahat, emb_wrong).mean().item())

    if img_B is not None:
        B_crop = _to_tensor(_crop_face(img_B), device)
        emb_B = arc.get_emb(B_crop)
        if emb_B is not None and emb_C is not None:
            metrics["arc_sim_C_B"] = float(arc.compute_sim(emb_C, emb_B).mean().item())
            alpha = args.alpha
            emb_mid = torch.nn.functional.normalize((1.0 - alpha) * emb_A + alpha * emb_B, dim=-1)
            metrics["arc_sim_C_mid"] = float(arc.compute_sim(emb_C, emb_mid).mean().item())


    try:
        import lpips
        loss_fn = lpips.LPIPS(net="alex").to(device)

        def lpips_pair(a, b):
            ta = _to_tensor(a, device) * 2.0 - 1.0
            tb = _to_tensor(b, device) * 2.0 - 1.0
            return float(loss_fn(ta, tb).mean().item())

        metrics["lpips_Ahat_A"] = lpips_pair(img_Ahat, img_A)
        if img_B is not None:
            metrics["lpips_C_B"] = lpips_pair(img_C, img_B)
    except Exception:
        pass


    metrics["l1_Ahat_A"] = float(np.mean(np.abs(img_Ahat - img_A)))
    metrics["l1_wrong_A"] = float(np.mean(np.abs(img_wrong - img_A)))

    print(json.dumps(metrics, indent=2))
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
