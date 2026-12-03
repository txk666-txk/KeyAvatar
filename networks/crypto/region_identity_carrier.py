import torch
import torch.nn as nn
import torch.nn.functional as F


class RegionIdentityCarrier(nn.Module):
    """Region-wise luma/structure carrier toward a teacher identity.

    This module is intentionally parameter-free. It gives the encrypted face a
    distributed low-frequency target in eyes/nose/mouth/cheek regions, instead
    of letting ArcFace-away find tiny local artifact shortcuts.
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def _cfg(config, key, default):
        if config is None:
            return default
        return config.get(f"crypto.{key}", default)

    @staticmethod
    def _match_batch(x, batch_size):
        if x is None or x.shape[0] == batch_size:
            return x
        if x.shape[0] == 1:
            return x.expand(batch_size, -1, -1, -1)
        reps = (batch_size // x.shape[0]) + 1
        return x.repeat(reps, 1, 1, 1)[:batch_size]

    @staticmethod
    def _bgr_luma(img_bhwc):
        b, g, r = img_bhwc[..., 0], img_bhwc[..., 1], img_bhwc[..., 2]
        return (0.114 * b + 0.587 * g + 0.299 * r).unsqueeze(-1)

    @staticmethod
    def _masked_mean(x, mask, eps=1e-6):
        if x.dim() == 3:
            x = x.unsqueeze(-1)
        if mask.dim() == 3:
            mask = mask.unsqueeze(-1)
        mask = torch.clamp(mask.float(), min=0.0, max=1.0).to(dtype=x.dtype)
        num = (x * mask).sum(dim=(1, 2, 3))
        den = torch.clamp(mask.sum(dim=(1, 2, 3)), min=eps)
        return num / den

    @staticmethod
    def _masked_l1(x, y, mask, eps=1e-6):
        return RegionIdentityCarrier._masked_mean(torch.abs(x - y), mask, eps=eps).mean()

    @staticmethod
    def _masked_std(x, mask, eps=1e-6):
        mean = RegionIdentityCarrier._masked_mean(x, mask, eps=eps).view(-1, 1, 1, 1)
        var = RegionIdentityCarrier._masked_mean((x - mean).pow(2), mask, eps=eps)
        return torch.sqrt(var + eps)

    @staticmethod
    def _lowpass_luma(y_bhw1, k):
        if k is None or k <= 1:
            return y_bhw1
        if k % 2 == 0:
            k += 1
        y = y_bhw1.permute(0, 3, 1, 2)
        y = F.avg_pool2d(y.float(), kernel_size=k, stride=1, padding=k // 2).to(dtype=y_bhw1.dtype)
        return y.permute(0, 2, 3, 1)

    @staticmethod
    def _grad_mag(y_bhw1):
        y = y_bhw1[..., 0]
        dx = torch.abs(y[:, :, 1:] - y[:, :, :-1])
        dy = torch.abs(y[:, 1:, :] - y[:, :-1, :])
        dx = torch.cat([dx, dx[:, :, -1:]], dim=2) if dx.shape[2] > 0 else torch.zeros_like(y)
        dy = torch.cat([dy, dy[:, -1:, :]], dim=1) if dy.shape[1] > 0 else torch.zeros_like(y)
        return (dx + dy).unsqueeze(-1)

    def _build_region_masks(self, face_mask_bhw, config):
        if face_mask_bhw is None:
            return {}
        mask = torch.clamp(face_mask_bhw.float(), min=0.0, max=1.0)
        if mask.dim() != 3:
            return {}

        bsz, height, width = mask.shape
        device = mask.device
        yy = torch.arange(height, device=device, dtype=torch.float32).view(height, 1)
        xx = torch.arange(width, device=device, dtype=torch.float32).view(1, width)

        eye_y = float(self._cfg(config, "region_carrier_eye_y", 0.42))
        eye_dx = float(self._cfg(config, "region_carrier_eye_dx", 0.16))
        nose_y = float(self._cfg(config, "region_carrier_nose_y", 0.57))
        mouth_y = float(self._cfg(config, "region_carrier_mouth_y", 0.73))
        cheek_y = float(self._cfg(config, "region_carrier_cheek_y", 0.61))
        cheek_dx = float(self._cfg(config, "region_carrier_cheek_dx", 0.24))

        spreads = {
            "eye": (
                float(self._cfg(config, "region_carrier_eye_sx", 0.13)),
                float(self._cfg(config, "region_carrier_eye_sy", 0.085)),
            ),
            "nose": (
                float(self._cfg(config, "region_carrier_nose_sx", 0.12)),
                float(self._cfg(config, "region_carrier_nose_sy", 0.14)),
            ),
            "mouth": (
                float(self._cfg(config, "region_carrier_mouth_sx", 0.18)),
                float(self._cfg(config, "region_carrier_mouth_sy", 0.095)),
            ),
            "cheek": (
                float(self._cfg(config, "region_carrier_cheek_sx", 0.14)),
                float(self._cfg(config, "region_carrier_cheek_sy", 0.16)),
            ),
            "inner": (
                float(self._cfg(config, "region_carrier_inner_sx", 0.33)),
                float(self._cfg(config, "region_carrier_inner_sy", 0.38)),
            ),
        }

        def gaussian2d(x_rel, y_rel, cx, cy, sx, sy):
            sx = max(float(sx), 1e-3)
            sy = max(float(sy), 1e-3)
            return torch.exp(-0.5 * (((x_rel - float(cx)) / sx) ** 2 + ((y_rel - float(cy)) / sy) ** 2))

        regions = {name: torch.zeros_like(mask) for name in ("eye", "nose", "mouth", "cheek", "inner")}
        for bidx in range(bsz):
            ys, xs = torch.where(mask[bidx] > 0.35)
            if ys.numel() < 10:
                for name in regions:
                    regions[name][bidx] = mask[bidx]
                continue

            y0, y1 = ys.min().item(), ys.max().item()
            x0, x1 = xs.min().item(), xs.max().item()
            h = max(y1 - y0 + 1, 1)
            w = max(x1 - x0 + 1, 1)
            x_rel = (xx - float(x0)) / float(w)
            y_rel = (yy - float(y0)) / float(h)

            eye_l = gaussian2d(x_rel, y_rel, 0.5 - eye_dx, eye_y, *spreads["eye"])
            eye_r = gaussian2d(x_rel, y_rel, 0.5 + eye_dx, eye_y, *spreads["eye"])
            cheek_l = gaussian2d(x_rel, y_rel, 0.5 - cheek_dx, cheek_y, *spreads["cheek"])
            cheek_r = gaussian2d(x_rel, y_rel, 0.5 + cheek_dx, cheek_y, *spreads["cheek"])

            regions["eye"][bidx] = torch.maximum(eye_l, eye_r) * mask[bidx]
            regions["nose"][bidx] = gaussian2d(x_rel, y_rel, 0.5, nose_y, *spreads["nose"]) * mask[bidx]
            regions["mouth"][bidx] = gaussian2d(x_rel, y_rel, 0.5, mouth_y, *spreads["mouth"]) * mask[bidx]
            regions["cheek"][bidx] = torch.maximum(cheek_l, cheek_r) * mask[bidx]
            regions["inner"][bidx] = gaussian2d(x_rel, y_rel, 0.5, 0.57, *spreads["inner"]) * mask[bidx]

        blur_k = int(self._cfg(config, "region_carrier_mask_blur_k", 5))
        if blur_k > 1:
            if blur_k % 2 == 0:
                blur_k += 1
            sigma = max(float(self._cfg(config, "region_carrier_mask_blur_sigma", 1.2)), 0.1)
            for name, m in list(regions.items()):
                regions[name] = F.avg_pool2d(
                    m.unsqueeze(1).float(),
                    kernel_size=blur_k,
                    stride=1,
                    padding=blur_k // 2,
                ).squeeze(1).to(dtype=mask.dtype)

        gamma = float(self._cfg(config, "region_carrier_mask_gamma", 0.9))
        gamma = min(max(gamma, 0.5), 2.5)
        if abs(gamma - 1.0) > 1e-6:
            for name, m in list(regions.items()):
                regions[name] = torch.clamp(m, min=0.0, max=1.0).pow(gamma)

        min_cov = float(self._cfg(config, "region_carrier_min_coverage", 0.12))
        min_cov = min(max(min_cov, 0.0), 0.60)
        if min_cov > 0.0:
            for name, m in list(regions.items()):
                cov = float(m.mean().detach().item())
                if cov < min_cov:
                    blend = min(max((min_cov - cov) / max(min_cov, 1e-6), 0.0), 1.0)
                    blend = max(blend, float(self._cfg(config, "region_carrier_min_blend", 0.18)))
                    regions[name] = (1.0 - blend) * m + blend * mask

        return {name: torch.clamp(m, min=0.0, max=1.0) for name, m in regions.items()}

    def forward(self, pred_bhwc, source_bhwc, teacher_bhwc, face_mask_bhw, config=None):
        pred_bhwc = torch.clamp(pred_bhwc, min=0.0, max=1.0)
        source_bhwc = torch.clamp(source_bhwc, min=0.0, max=1.0)
        teacher_bhwc = self._match_batch(teacher_bhwc, pred_bhwc.shape[0])
        teacher_bhwc = torch.clamp(teacher_bhwc, min=0.0, max=1.0)

        regions = self._build_region_masks(face_mask_bhw, config)
        zero = pred_bhwc.new_tensor(0.0)
        if not regions:
            return {
                "loss": zero,
                "loss_luma_stat": zero,
                "loss_grad_stat": zero,
                "loss_lowfreq": zero,
                "loss_source_floor": zero,
                "loss_visible_direction": zero,
                "region_change": zero,
                "region_lowfreq_change": zero,
                "teacher_gap": zero,
                "coverage": zero,
                "visible_direction_cos": zero,
                "visible_direction_mag": zero,
            }

        pred_y = self._bgr_luma(pred_bhwc)
        source_y = self._bgr_luma(source_bhwc)
        teacher_y = self._bgr_luma(teacher_bhwc)
        alpha = float(self._cfg(config, "region_carrier_target_alpha", 0.72))
        alpha = min(max(alpha, 0.0), 1.0)
        target_y = alpha * teacher_y + (1.0 - alpha) * source_y

        lp_k = int(self._cfg(config, "region_carrier_lowfreq_k", 17))
        pred_lp = self._lowpass_luma(pred_y, lp_k)
        source_lp = self._lowpass_luma(source_y, lp_k)
        target_lp = self._lowpass_luma(target_y, lp_k)


        use_lowfreq_ref = bool(self._cfg(config, "region_carrier_use_lowfreq_reference", False))
        stat_pred_y = pred_lp if use_lowfreq_ref else pred_y
        stat_target_y = target_lp if use_lowfreq_ref else target_y
        grad_pred_y = pred_lp if use_lowfreq_ref else pred_y
        grad_target_y = target_lp if use_lowfreq_ref else target_y

        pred_grad = self._grad_mag(grad_pred_y)
        target_grad = self._grad_mag(grad_target_y)

        weights = {
            "eye": float(self._cfg(config, "region_carrier_eye_w", 1.25)),
            "nose": float(self._cfg(config, "region_carrier_nose_w", 1.05)),
            "mouth": float(self._cfg(config, "region_carrier_mouth_w", 1.15)),
            "cheek": float(self._cfg(config, "region_carrier_cheek_w", 0.85)),
            "inner": float(self._cfg(config, "region_carrier_inner_w", 0.65)),
        }
        std_w = float(self._cfg(config, "region_carrier_stat_std_weight", 0.35))

        loss_luma_stat = zero
        loss_grad_stat = zero
        loss_lowfreq = zero
        loss_visible_direction = zero
        visible_direction_cos = zero
        visible_direction_mag = zero
        union_mask = torch.zeros_like(face_mask_bhw.float()) if face_mask_bhw is not None else None
        weight_sum = 0.0
        visible_weight_sum = 0.0
        visible_margin = float(self._cfg(config, "visible_direction_margin", 0.42))
        visible_min_ratio = max(float(self._cfg(config, "visible_direction_min_ratio", 0.50)), 0.0)
        visible_amp_weight = max(float(self._cfg(config, "visible_direction_amp_weight", 0.65)), 0.0)
        visible_min_floor = max(float(self._cfg(config, "visible_direction_min_floor", 0.0)), 0.0)
        visible_weights = {
            "eye": float(self._cfg(config, "visible_direction_eye_w", 0.0)),
            "nose": float(self._cfg(config, "visible_direction_nose_w", 1.20)),
            "mouth": float(self._cfg(config, "visible_direction_mouth_w", 1.15)),
            "cheek": float(self._cfg(config, "visible_direction_cheek_w", 1.05)),
            "inner": float(self._cfg(config, "visible_direction_inner_w", 1.00)),
        }
        enable_visible_direction = bool(self._cfg(config, "enable_visible_feature_direction", False))
        for name, mask in regions.items():
            w = max(weights.get(name, 1.0), 0.0)
            if w <= 0.0:
                continue
            mean_p = self._masked_mean(stat_pred_y, mask)
            mean_t = self._masked_mean(stat_target_y, mask)
            std_p = self._masked_std(stat_pred_y, mask)
            std_t = self._masked_std(stat_target_y, mask)
            grad_p = self._masked_mean(pred_grad, mask)
            grad_t = self._masked_mean(target_grad, mask)

            loss_luma_stat = loss_luma_stat + w * (
                torch.abs(mean_p - mean_t).mean() + std_w * torch.abs(std_p - std_t).mean()
            )
            loss_grad_stat = loss_grad_stat + w * torch.abs(grad_p - grad_t).mean()
            loss_lowfreq = loss_lowfreq + w * self._masked_l1(pred_lp, target_lp, mask)
            union_mask = torch.maximum(union_mask, torch.clamp(mask, min=0.0, max=1.0))
            weight_sum += w

            vw = max(visible_weights.get(name, 0.0), 0.0)
            if enable_visible_direction and vw > 0.0:
                m = torch.clamp(mask.float(), min=0.0, max=1.0).unsqueeze(-1)
                delta_pred = (pred_lp - source_lp) * m
                delta_tgt = (target_lp - source_lp) * m
                dot = (delta_pred * delta_tgt).sum(dim=(1, 2, 3))
                pred_norm = torch.sqrt(delta_pred.float().pow(2).sum(dim=(1, 2, 3)) + 1.0e-8)
                tgt_norm = torch.sqrt(delta_tgt.float().pow(2).sum(dim=(1, 2, 3)) + 1.0e-8)
                cos = dot / (pred_norm * tgt_norm + 1.0e-8)
                cos_loss = torch.clamp(pred_lp.new_tensor(visible_margin) - cos, min=0.0).mean()

                pred_mag = self._masked_l1(pred_lp, source_lp, mask)
                tgt_mag = self._masked_l1(target_lp, source_lp, mask).detach()
                min_mag = torch.clamp(tgt_mag * visible_min_ratio, min=visible_min_floor)
                amp_loss = torch.clamp(min_mag - pred_mag, min=0.0)
                loss_visible_direction = loss_visible_direction + vw * (cos_loss + visible_amp_weight * amp_loss)
                visible_direction_cos = visible_direction_cos + vw * cos.detach().mean()
                visible_direction_mag = visible_direction_mag + vw * pred_mag.detach()
                visible_weight_sum += vw

        if weight_sum > 0.0:
            inv = 1.0 / weight_sum
            loss_luma_stat = loss_luma_stat * inv
            loss_grad_stat = loss_grad_stat * inv
            loss_lowfreq = loss_lowfreq * inv
        if visible_weight_sum > 0.0:
            inv_visible = 1.0 / visible_weight_sum
            loss_visible_direction = loss_visible_direction * inv_visible
            visible_direction_cos = visible_direction_cos * inv_visible
            visible_direction_mag = visible_direction_mag * inv_visible

        union_mask = torch.clamp(union_mask, min=0.0, max=1.0)
        region_change = self._masked_l1(pred_y, source_y, union_mask).detach()
        lowfreq_change = self._masked_l1(pred_lp, source_lp, union_mask)
        teacher_gap = self._masked_l1(pred_lp, target_lp, union_mask).detach()

        min_change = float(self._cfg(config, "region_carrier_source_floor", 0.0))
        loss_source_floor = torch.clamp(pred_bhwc.new_tensor(min_change) - lowfreq_change, min=0.0)

        loss = loss_luma_stat + loss_grad_stat + loss_lowfreq + loss_source_floor
        return {
            "loss": loss,
            "loss_luma_stat": loss_luma_stat,
            "loss_grad_stat": loss_grad_stat,
            "loss_lowfreq": loss_lowfreq,
            "loss_source_floor": loss_source_floor,
            "loss_visible_direction": loss_visible_direction,
            "region_change": region_change,
            "region_lowfreq_change": lowfreq_change.detach(),
            "teacher_gap": teacher_gap,
            "coverage": union_mask.mean().detach(),
            "visible_direction_cos": visible_direction_cos.detach(),
            "visible_direction_mag": visible_direction_mag.detach(),
        }
