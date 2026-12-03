import re

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from keyavatar_core.kornia_ops import dilation, erosion, gaussian_blur2d


class CryptoHelperMixin:
        def _crop_face_for_arcface(self, img_bhwc, mask_bhw=None):
            """Crop face region using mask (if provided) and resize for ArcFace.
            Args:
                img_bhwc: [B, H, W, 3] in [0,1]
                mask_bhw: [B, H, W] or None
            Returns:
                img_bchw: [B, 3, S, S]
            """
            B, H, W, _ = img_bhwc.shape
            crop_size = int(self.config.get("crypto.crop_size", 160))
            margin_ratio = float(self.config.get("crypto.crop_margin", 0.2))

            img_bchw = img_bhwc.permute(0, 3, 1, 2)
            crops = []
            apply_mask_bg = bool(self.config.get("crypto.arcface_apply_mask_bg", True))

            for b in range(B):
                img_one = img_bchw[b:b+1]
                if mask_bhw is not None:
                    mask = mask_bhw[b]
                    if apply_mask_bg:
                        m = torch.clamp(mask.float(), min=0.0, max=1.0)
                        blur_k = int(self.config.get("crypto.arcface_mask_blur_k", 5))
                        if blur_k > 1:
                            m = self._avg_blur_mask(m.view(1, H, W), blur_k).view(H, W)
                        m3 = m.view(1, 1, H, W)
                        img_one = img_one * m3 + (1.0 - m3)
                    ys, xs = torch.where(mask > 0.5)
                    if ys.numel() > 10:
                        y0, y1 = ys.min().item(), ys.max().item()
                        x0, x1 = xs.min().item(), xs.max().item()
                        h = y1 - y0 + 1
                        w = x1 - x0 + 1
                        pad = int(max(h, w) * margin_ratio)
                        y0 = max(0, y0 - pad)
                        x0 = max(0, x0 - pad)
                        y1 = min(H - 1, y1 + pad)
                        x1 = min(W - 1, x1 + pad)
                    else:

                        cy, cx = H // 2, W // 2
                        box = int(min(H, W) * 0.4)
                        y0, y1 = max(0, cy - box), min(H - 1, cy + box)
                        x0, x1 = max(0, cx - box), min(W - 1, cx + box)
                else:
                    cy, cx = H // 2, W // 2
                    box = int(min(H, W) * 0.4)
                    y0, y1 = max(0, cy - box), min(H - 1, cy + box)
                    x0, x1 = max(0, cx - box), min(W - 1, cx + box)

                crop = img_one[:, :, y0:y1, x0:x1]
                crop_dtype = crop.dtype
                crop = F.interpolate(crop.float(), size=(crop_size, crop_size), mode="bilinear", align_corners=False).to(crop_dtype)
                crops.append(crop)

            return torch.cat(crops, dim=0)

        def _lowpass_bhwc(self, img_bhwc, k=8):
            """Low-pass filter via average pooling (BHWC -> BHWC)."""
            if k is None or k <= 1:
                return img_bhwc
            b, h, w, c = img_bhwc.shape
            img_bchw = img_bhwc.permute(0, 3, 1, 2)
            img_bchw = F.avg_pool2d(img_bchw, kernel_size=k, stride=k, padding=0)
            lp_dtype = img_bchw.dtype
            img_bchw = F.interpolate(img_bchw.float(), size=(h, w), mode="bilinear", align_corners=False).to(lp_dtype)
            return img_bchw.permute(0, 2, 3, 1)

        def _match_batch_bhwc(self, ref_bhwc, batch_size):
            """Repeat a BHWC reference to match the current batch."""
            if ref_bhwc is None or ref_bhwc.shape[0] == batch_size:
                return ref_bhwc
            if ref_bhwc.shape[0] == 1:
                return ref_bhwc.expand(batch_size, -1, -1, -1)
            reps = (batch_size // ref_bhwc.shape[0]) + 1
            return ref_bhwc.repeat(reps, 1, 1, 1)[:batch_size]

        def _avg_blur_mask(self, mask_bhw, k=5):
            if mask_bhw is None or k is None or int(k) <= 1:
                return mask_bhw
            k = int(k)
            if k % 2 == 0:
                k += 1
            if mask_bhw.dim() == 3:
                x = mask_bhw.unsqueeze(1)
                squeeze = True
            else:
                x = mask_bhw
                squeeze = False
            y = F.avg_pool2d(x.float(), kernel_size=k, stride=1, padding=k // 2)
            y = y.to(dtype=x.dtype)
            return y.squeeze(1) if squeeze else y

        def _soft_threshold_mask(self, mask_bhw, low=0.35, high=0.65):
            if mask_bhw is None:
                return None
            low = float(low)
            high = float(high)
            high = max(high, low + 1e-4)
            t = torch.clamp((mask_bhw.float() - low) / (high - low), 0.0, 1.0)
            t = t * t * (3.0 - 2.0 * t)
            return t.to(dtype=mask_bhw.dtype)

        def _teacher_foreground_mask(self, img_bhwc):
            """Approximate rendered-teacher foreground from the white background."""
            if img_bhwc is None:
                return None
            img = torch.clamp(img_bhwc.float(), min=0.0, max=1.0)
            white_thr = float(self.config.get("crypto.teacher_face_white_thr", 0.965))
            white_thr = min(max(white_thr, 0.80), 0.995)

            fg = (img.min(dim=-1).values < white_thr).float()
            fg_blur_k = int(self.config.get("crypto.teacher_face_fg_blur_k", 5))
            if fg_blur_k > 1:
                fg = self._avg_blur_mask(fg, fg_blur_k)
            return torch.clamp(fg, min=0.0, max=1.0)

        def _teacher_face_core_mask(self, img_bhwc):
            """Build a conservative face-only teacher mask, excluding hair/neck/clothes.

            The teacher render is still stored as the full avatar image. This mask is
            only used to build face-only references for target identity/teacher losses.
            """
            fg = self._teacher_foreground_mask(img_bhwc)
            if fg is None:
                return None
            if fg.dim() != 3:
                return None

            top_trim = float(self.config.get("crypto.teacher_face_top_trim", 0.18))
            bottom_trim = float(self.config.get("crypto.teacher_face_bottom_trim", 0.28))
            side_trim = float(self.config.get("crypto.teacher_face_side_trim", 0.11))
            soft = float(self.config.get("crypto.teacher_face_soft_ratio", 0.08))
            gamma = float(self.config.get("crypto.teacher_face_gamma", 1.15))
            neck_notch_h = float(self.config.get("crypto.teacher_face_neck_notch_h", 0.10))
            neck_notch_w = float(self.config.get("crypto.teacher_face_neck_notch_w", 0.34))
            top_trim = min(max(top_trim, 0.0), 0.35)
            bottom_trim = min(max(bottom_trim, 0.0), 0.55)
            side_trim = min(max(side_trim, 0.0), 0.30)
            soft = min(max(soft, 0.02), 0.22)
            gamma = min(max(gamma, 0.5), 3.0)
            neck_notch_h = min(max(neck_notch_h, 0.0), 0.35)
            neck_notch_w = min(max(neck_notch_w, 0.0), 0.80)

            def _smoothstep(t):
                t = torch.clamp(t, 0.0, 1.0)
                return t * t * (3.0 - 2.0 * t)

            B, H, W = fg.shape
            yy = torch.arange(H, device=fg.device, dtype=fg.dtype).view(H, 1)
            xx = torch.arange(W, device=fg.device, dtype=fg.dtype).view(1, W)
            out = torch.zeros_like(fg)
            for b in range(B):
                ys, xs = torch.where(fg[b] > 0.08)
                if ys.numel() < 10:
                    continue
                y0, y1 = ys.min().item(), ys.max().item()
                x0, x1 = xs.min().item(), xs.max().item()
                h = max(y1 - y0 + 1, 1)
                w = max(x1 - x0 + 1, 1)
                y0 = int(y0 + h * top_trim)
                y1 = int(y1 - h * bottom_trim)
                x0 = int(x0 + w * side_trim)
                x1 = int(x1 - w * side_trim)
                y0, y1 = max(0, y0), min(H - 1, y1)
                x0, x1 = max(0, x0), min(W - 1, x1)
                if y1 <= y0 or x1 <= x0:
                    continue

                x_rel = (xx - float(x0)) / max(float(x1 - x0), 1.0)
                y_rel = (yy - float(y0)) / max(float(y1 - y0), 1.0)
                sx = soft
                sy = soft
                core = (
                    _smoothstep(x_rel / sx)
                    * _smoothstep((1.0 - x_rel) / sx)
                    * _smoothstep(y_rel / sy)
                    * _smoothstep((1.0 - y_rel) / sy)
                )
                if neck_notch_h > 0.0 and neck_notch_w > 0.0:
                    dx = torch.abs(x_rel - 0.5)
                    notch_x = _smoothstep(((0.5 * neck_notch_w) - dx) / sx)
                    notch_y = _smoothstep((y_rel - (1.0 - neck_notch_h)) / sy)
                    core = core * (1.0 - notch_x * notch_y)
                if abs(gamma - 1.0) > 1e-6:
                    core = torch.clamp(core, 0.0, 1.0).pow(gamma)
                out[b] = torch.clamp(core, 0.0, 1.0) * fg[b]

            erode_k = int(self.config.get("crypto.teacher_face_erode_k", 1))
            out = self._erode_mask(out, erode_k)
            blur_k = int(self.config.get("crypto.teacher_face_mask_blur_k", 9))
            if out is not None and blur_k > 1:
                out = self._avg_blur_mask(out, blur_k)
            return torch.clamp(out, min=0.0, max=1.0) if out is not None else None

        def _build_face_only_teacher_ref(self, teacher_img, source_img=None, bg_mode=None):
            """Return teacher image with hair/nonface replaced by white or source."""
            if teacher_img is None:
                return None, None
            mask = self._teacher_face_core_mask(teacher_img)
            if mask is None:
                return teacher_img, None
            bg_mode = str(bg_mode or self.config.get("crypto.teacher_face_bg_mode", "source")).lower()
            if bg_mode == "source" and source_img is not None:
                bg = self._match_batch_bhwc(source_img, teacher_img.shape[0])
            else:
                bg = torch.ones_like(teacher_img)
            mask3 = torch.clamp(mask, min=0.0, max=1.0).unsqueeze(-1)
            face_img = teacher_img * mask3 + bg * (1.0 - mask3)
            return torch.clamp(face_img, min=0.0, max=1.0), mask

        def _erode_mask(self, mask_bhw, k=3):
            """Erode mask to avoid supervising unstable boundary pixels."""
            if mask_bhw is None or k is None or k <= 1:
                return mask_bhw
            if mask_bhw.dim() == 3:
                m = mask_bhw.unsqueeze(1)
            else:
                m = mask_bhw
            kernel = torch.ones((k, k), device=m.device)
            m = erosion(m, kernel)
            if mask_bhw.dim() == 3:
                m = m.squeeze(1)
            return m

        def _detach_tree(self, obj):
            """Detach tensors in nested dict/list/tuple containers."""
            if torch.is_tensor(obj):
                return obj.detach()
            if isinstance(obj, dict):
                return {k: self._detach_tree(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [self._detach_tree(v) for v in obj]
            if isinstance(obj, tuple):
                return tuple(self._detach_tree(v) for v in obj)
            return obj

        def _focus_crypto_mask(self, mask_bhw):
            """Optionally tighten crypto supervision mask to reduce hair/neck/clothes interference."""
            if mask_bhw is None:
                return None
            m = mask_bhw.float()
            strict_face_only = bool(self.config.get("crypto.strict_face_encrypt_only", False))
            reduce_nonface = bool(self.config.get("crypto.reduce_nonface_interference", False)) or strict_face_only
            if not reduce_nonface:
                return m

            top_trim = float(self.config.get("crypto.face_top_trim", 0.02))
            bottom_trim = float(self.config.get("crypto.face_bottom_trim", 0.20))
            side_trim = float(self.config.get("crypto.face_side_trim", 0.06))
            soft_ratio = float(self.config.get("crypto.face_focus_soft_ratio", 0.06))
            focus_gamma = float(self.config.get("crypto.face_focus_gamma", 1.0))
            legacy_double_trim = bool(self.config.get("crypto.face_focus_legacy_double_trim", False))

            neck_notch_h = float(self.config.get("crypto.face_neck_notch_h", 0.0))
            neck_notch_w = float(self.config.get("crypto.face_neck_notch_w", 0.0))
            if strict_face_only:
                top_trim = max(top_trim, float(self.config.get("crypto.strict_face_top_trim", 0.03)))
                bottom_trim = max(bottom_trim, float(self.config.get("crypto.strict_face_bottom_trim", 0.13)))
                side_trim = max(side_trim, float(self.config.get("crypto.strict_face_side_trim", 0.035)))
                neck_notch_h = max(neck_notch_h, float(self.config.get("crypto.strict_face_neck_notch_h", 0.05)))
                neck_notch_w = max(neck_notch_w, float(self.config.get("crypto.strict_face_neck_notch_w", 0.22)))
                soft_ratio = min(soft_ratio, float(self.config.get("crypto.strict_face_soft_ratio_max", 0.08)))
            top_trim = min(max(top_trim, 0.0), 0.3)
            bottom_trim = min(max(bottom_trim, 0.0), 0.5)
            side_trim = min(max(side_trim, 0.0), 0.25)
            soft_ratio = min(max(soft_ratio, 0.01), 0.20)
            focus_gamma = min(max(focus_gamma, 0.5), 3.0)
            neck_notch_h = min(max(neck_notch_h, 0.0), 0.3)
            neck_notch_w = min(max(neck_notch_w, 0.0), 0.8)

            def _smoothstep(t):
                t = torch.clamp(t, 0.0, 1.0)
                return t * t * (3.0 - 2.0 * t)

            B, H, W = m.shape
            out = torch.zeros_like(m)
            for b in range(B):
                ys, xs = torch.where(m[b] > 0.5)
                if ys.numel() < 10:
                    out[b] = m[b]
                    continue
                y0, y1 = ys.min().item(), ys.max().item()
                x0, x1 = xs.min().item(), xs.max().item()
                h = y1 - y0 + 1
                w = x1 - x0 + 1

                y0 = int(y0 + h * top_trim)
                y1 = int(y1 - h * bottom_trim)
                x0 = int(x0 + w * side_trim)
                x1 = int(x1 - w * side_trim)

                y0 = max(0, min(H - 1, y0))
                y1 = max(0, min(H - 1, y1))
                x0 = max(0, min(W - 1, x0))
                x1 = max(0, min(W - 1, x1))
                if y1 <= y0 or x1 <= x0:
                    out[b] = m[b]
                    continue


                yy = torch.arange(H, device=m.device, dtype=torch.float32).view(H, 1)
                xx = torch.arange(W, device=m.device, dtype=torch.float32).view(1, W)
                x_rel = (xx - float(x0)) / max(float(x1 - x0), 1.0)
                y_rel = (yy - float(y0)) / max(float(y1 - y0), 1.0)

                sx = soft_ratio
                sy = soft_ratio


                if legacy_double_trim:
                    left_w = _smoothstep((x_rel - side_trim) / sx)
                    right_w = _smoothstep(((1.0 - side_trim) - x_rel) / sx)
                    top_w = _smoothstep((y_rel - top_trim) / sy)
                    bottom_w = _smoothstep(((1.0 - bottom_trim) - y_rel) / sy)
                else:
                    left_w = _smoothstep(x_rel / sx)
                    right_w = _smoothstep((1.0 - x_rel) / sx)
                    top_w = _smoothstep(y_rel / sy)
                    bottom_w = _smoothstep((1.0 - y_rel) / sy)
                core = left_w * right_w * top_w * bottom_w


                if neck_notch_h > 0.0 and neck_notch_w > 0.0:
                    dx = torch.abs(x_rel - 0.5)
                    notch_x = _smoothstep(((0.5 * neck_notch_w) - dx) / sx)
                    notch_y = _smoothstep((y_rel - (1.0 - neck_notch_h)) / sy)
                    core = core * (1.0 - notch_x * notch_y)

                if abs(focus_gamma - 1.0) > 1e-6:
                    core = torch.clamp(core, min=0.0, max=1.0).pow(focus_gamma)

                out[b] = torch.clamp(core, 0.0, 1.0) * m[b]

            focus_erode_k = int(self.config.get("crypto.face_focus_erode_k", 0))
            out = self._erode_mask(out, focus_erode_k)
            return out

        def _build_crypto_regions(self, face_mask_bhw, full_fg_bhw=None, branch="enc"):
            """
            Build soft region masks for crypto supervision:
            - core: identity-driving inner-face region
            - transition: soft ring around core for naturalness/boundary blending
            - face_soft: core + transition
            - nonface: foreground excluding face_soft
            """
            if face_mask_bhw is None:
                return {"raw": None, "core": None, "transition": None, "face_soft": None, "nonface": None}

            branch = str(branch).lower()

            def _cfg(key, default):
                bk = f"crypto.{key}_{branch}"
                if bk in self.config:
                    return self.config.get(bk)
                return self.config.get(f"crypto.{key}", default)

            raw = torch.clamp(face_mask_bhw.float(), min=0.0, max=1.0)
            core = self._focus_crypto_mask(raw)
            if core is None:
                core = raw
            core = torch.clamp(core.float(), min=0.0, max=1.0)

            transition = torch.zeros_like(core)
            if bool(_cfg("transition_ring_enable", True)):
                dilate_k = int(_cfg("transition_ring_dilate_k", 9))
                if dilate_k > 1 and dilate_k % 2 == 0:
                    dilate_k += 1

                if dilate_k > 1:
                    kern = torch.ones((dilate_k, dilate_k), device=core.device)
                    dilated = dilation(raw.unsqueeze(1), kern).squeeze(1)
                    transition = torch.clamp(dilated - core, min=0.0, max=1.0)
                else:
                    transition = torch.clamp(raw - core, min=0.0, max=1.0)

                if bool(_cfg("transition_ring_face_only", False)):
                    transition = transition * raw

                if full_fg_bhw is not None and bool(_cfg("transition_ring_fg_only", True)):
                    transition = transition * torch.clamp(full_fg_bhw.float(), min=0.0, max=1.0)

                ring_erode_k = int(_cfg("transition_ring_erode_k", 0))
                transition = self._erode_mask(transition, ring_erode_k)
                if transition is None:
                    transition = torch.zeros_like(core)

                blur_k = int(_cfg("transition_ring_blur_k", 5))
                if blur_k > 1:
                    if blur_k % 2 == 0:
                        blur_k += 1
                    blur_sigma = max(0.1, float(_cfg("transition_ring_blur_sigma", 1.0)))
                    transition = gaussian_blur2d(
                        transition.unsqueeze(1),
                        kernel_size=(blur_k, blur_k),
                        sigma=(blur_sigma, blur_sigma),
                    ).squeeze(1)

                ring_w = float(_cfg("transition_ring_weight", 0.55))
                ring_w = min(max(ring_w, 0.0), 1.0)
                transition = torch.clamp(transition * ring_w, min=0.0, max=1.0)

            face_soft = torch.clamp(core + transition, min=0.0, max=1.0)
            face_exclude = face_soft
            if bool(_cfg("nonface_hard_exclude_transition", False)):
                trans_thr = float(_cfg("nonface_transition_hard_thr", 0.03))
                trans_thr = min(max(trans_thr, 0.0), 1.0)
                trans_hard = (transition > trans_thr).float()
                face_exclude = torch.clamp(core + trans_hard, min=0.0, max=1.0)
            face_dilate_k = int(_cfg("nonface_face_dilate_k", 0))
            if face_dilate_k > 1:
                if face_dilate_k % 2 == 0:
                    face_dilate_k += 1
                kern = torch.ones((face_dilate_k, face_dilate_k), device=face_exclude.device)
                face_exclude = dilation(face_exclude.unsqueeze(1), kern).squeeze(1)
                face_exclude = torch.clamp(face_exclude, min=0.0, max=1.0)
            if full_fg_bhw is not None:
                nonface = torch.clamp(full_fg_bhw.float() * (1.0 - face_exclude), min=0.0, max=1.0)
            else:
                nonface = torch.clamp(1.0 - face_exclude, min=0.0, max=1.0)
            nonface_erode_k = int(_cfg("nonface_region_erode_k", 0))
            nonface = self._erode_mask(nonface, nonface_erode_k)
            if nonface is None:
                nonface = torch.zeros_like(core)

            return {
                "raw": raw,
                "core": core,
                "transition": transition,
                "face_soft": face_soft,
                "nonface": nonface,
            }

        def _apply_nonface_passthrough(self, out_dict, ref_img=None, branch="enc"):
            """Keep non-face region from source image to suppress hair/neck seam artifacts."""
            branch = str(branch).lower()
            if branch not in ("enc", "dec", "wrong"):
                branch = "enc"
            is_enc_branch = branch == "enc"

            def _cfg(base_key, default):
                branch_key = f"{base_key}_{branch}"
                if branch_key in self.config:
                    return self.config.get(branch_key)
                return self.config.get(base_key, default)

            strict_face_only = bool(self.config.get("crypto.strict_face_encrypt_only", False))
            enable_passthrough = bool(
                _cfg("crypto.nonface_passthrough", strict_face_only)
            )
            if out_dict is None or (not enable_passthrough):
                return out_dict
            if out_dict.get("render_fuse", None) is None:
                return out_dict

            if ref_img is None:
                ref_img = self.img
            if ref_img is None:
                return out_dict

            face_mask = out_dict.get("raster_headmask", None)
            if face_mask is None:
                face_mask = self.mask.get("head", None)
            if face_mask is None:
                return out_dict

            face_mask = torch.clamp(face_mask.float(), min=0.0, max=1.0)

            focused = self._focus_crypto_mask(face_mask)
            if focused is not None:
                default_use_focus = True if is_enc_branch else False
                use_focus = bool(_cfg("crypto.nonface_passthrough_use_focus_mask", default_use_focus))
                if use_focus:
                    default_focus_blend = 1.0 if is_enc_branch else 0.2
                    focus_blend = float(_cfg("crypto.nonface_passthrough_focus_blend", default_focus_blend))
                else:
                    default_focus_blend_disabled = 0.35 if is_enc_branch else 0.12
                    focus_blend = float(
                        _cfg("crypto.nonface_passthrough_focus_blend_when_disabled", default_focus_blend_disabled)
                    )
                if strict_face_only:
                    focus_blend = max(focus_blend, float(self.config.get("crypto.strict_face_focus_blend", 1.0)))
                if self.config.get("crypto.reduce_nonface_interference", False):
                    min_focus_blend = float(self.config.get("crypto.nonface_passthrough_focus_blend_min", 0.25))
                    focus_blend = max(focus_blend, min_focus_blend)
                focus_blend = min(max(focus_blend, 0.0), 1.0)
                if focus_blend >= 1.0:
                    face_mask = focused
                elif focus_blend > 0.0:
                    face_mask = (1.0 - focus_blend) * face_mask + focus_blend * focused


            lower_suppress = float(_cfg("crypto.nonface_passthrough_lower_suppress", 0.0))
            if not is_enc_branch and f"crypto.nonface_passthrough_lower_suppress_{branch}" not in self.config:
                lower_suppress = min(
                    lower_suppress,
                    float(self.config.get("crypto.nonface_passthrough_lower_suppress_nonenc_max", 0.25)),
                )
            if strict_face_only:
                lower_suppress = max(lower_suppress, float(self.config.get("crypto.strict_face_lower_suppress", 0.55)))
            if lower_suppress > 0.0:
                lower_suppress = min(max(lower_suppress, 0.0), 1.0)
                lower_start = float(_cfg("crypto.nonface_passthrough_lower_start", 0.72))
                lower_soft = float(_cfg("crypto.nonface_passthrough_lower_soft", 0.12))
                if strict_face_only:
                    lower_start = min(lower_start, float(self.config.get("crypto.strict_face_lower_start", 0.68)))
                    lower_soft = max(lower_soft, float(self.config.get("crypto.strict_face_lower_soft", 0.14)))
                lower_start = min(max(lower_start, 0.45), 0.95)
                lower_soft = min(max(lower_soft, 0.02), 0.40)
                H = face_mask.shape[1]
                yy = torch.linspace(0.0, 1.0, steps=H, device=face_mask.device, dtype=face_mask.dtype).view(1, H, 1)
                t = torch.clamp((yy - lower_start) / lower_soft, 0.0, 1.0)
                neck_ramp = t * t * (3.0 - 2.0 * t)
                face_mask = face_mask * (1.0 - lower_suppress * neck_ramp)

            erode_k = int(_cfg("crypto.nonface_passthrough_erode_k", 0))
            if not is_enc_branch and f"crypto.nonface_passthrough_erode_k_{branch}" not in self.config:
                erode_k = min(erode_k, int(self.config.get("crypto.nonface_passthrough_erode_k_nonenc_max", 1)))
            if strict_face_only:
                erode_k = max(erode_k, int(self.config.get("crypto.strict_face_passthrough_erode_k", 1)))
            face_mask = self._erode_mask(face_mask, erode_k)

            blur_k = int(_cfg("crypto.nonface_passthrough_blur_k", 0))
            if not is_enc_branch and f"crypto.nonface_passthrough_blur_k_{branch}" not in self.config:
                blur_k = min(blur_k, int(self.config.get("crypto.nonface_passthrough_blur_k_nonenc_max", 5)))
            if strict_face_only:
                blur_k = max(blur_k, int(self.config.get("crypto.strict_face_passthrough_blur_k", 9)))
            if blur_k > 1:
                if blur_k % 2 == 0:
                    blur_k += 1
                blur_sigma = float(_cfg("crypto.nonface_passthrough_blur_sigma", 1.0))
                if not is_enc_branch and f"crypto.nonface_passthrough_blur_sigma_{branch}" not in self.config:
                    blur_sigma = min(
                        blur_sigma,
                        float(self.config.get("crypto.nonface_passthrough_blur_sigma_nonenc_max", 1.2)),
                    )
                if strict_face_only:
                    blur_sigma = max(blur_sigma, float(self.config.get("crypto.strict_face_passthrough_blur_sigma", 1.8)))
                blur_sigma = max(0.1, blur_sigma)
                face_mask = gaussian_blur2d(
                    face_mask[:, None], kernel_size=(blur_k, blur_k), sigma=(blur_sigma, blur_sigma)
                )[:, 0]

            if self.config.get("crypto.nonface_passthrough_fg_only", True):
                fg = self.mask.get("full", None)
                if fg is not None:
                    face_mask = face_mask * torch.clamp(fg.float(), min=0.0, max=1.0)
            else:
                fg = None

            face_mask = torch.clamp(face_mask, min=0.0, max=1.0)
            face_mask_3 = face_mask[..., None]
            nonface_mask = torch.clamp(1.0 - face_mask, min=0.0, max=1.0)
            if fg is not None:
                nonface_mask = nonface_mask * torch.clamp(fg.float(), min=0.0, max=1.0)
            render_fuse_raw = out_dict["render_fuse"]
            out_dict["render_fuse_raw"] = render_fuse_raw
            out_dict["passthrough_face_mask"] = face_mask
            out_dict["passthrough_nonface_mask"] = nonface_mask
            out_dict["render_fuse"] = face_mask_3 * render_fuse_raw + (1.0 - face_mask_3) * ref_img
            return out_dict

        def _tv_loss_bhwc(self, img_bhwc, mask_bhw=None):
            """Masked total-variation loss in BHWC layout."""
            dh = torch.abs(img_bhwc[:, 1:, :, :] - img_bhwc[:, :-1, :, :])
            dw = torch.abs(img_bhwc[:, :, 1:, :] - img_bhwc[:, :, :-1, :])

            if mask_bhw is not None:
                mh = (mask_bhw[:, 1:, :] * mask_bhw[:, :-1, :]).unsqueeze(-1)
                mw = (mask_bhw[:, :, 1:] * mask_bhw[:, :, :-1]).unsqueeze(-1)
                dh = dh * mh
                dw = dw * mw
                denom = torch.clamp(mh.mean() + mw.mean(), min=1e-6)
                return (dh.mean() + dw.mean()) / denom

            return dh.mean() + dw.mean()

        def _range_penalty_bhwc(self, img_bhwc, mask_bhw=None):
            """Penalize out-of-range and near-saturated colors to suppress white/black speckles."""
            hi = torch.relu(img_bhwc - 1.0)
            lo = torch.relu(0.0 - img_bhwc)
            p = hi + lo

            soft_margin = float(self.config.get("crypto.range_soft_margin", 0.02))
            soft_weight = float(self.config.get("crypto.range_soft_weight", 0.5))
            soft_margin = max(0.0, min(0.49, soft_margin))
            if soft_margin > 0.0 and soft_weight > 0.0:
                near_lo = torch.relu(soft_margin - img_bhwc)
                near_hi = torch.relu(img_bhwc - (1.0 - soft_margin))
                p = p + soft_weight * (near_lo + near_hi)
            if mask_bhw is None:
                return p.mean()
            m3 = mask_bhw.unsqueeze(-1).expand_as(img_bhwc)
            denom = torch.clamp(m3.mean(), min=1e-6)
            return (p * m3).mean() / denom

        def _spot_penalty_bhwc(self, img_bhwc, mask_bhw=None):
            """Suppress low-chroma white/black blobs (common ghost artifacts)."""
            lum = img_bhwc.mean(dim=-1)
            cmax = torch.max(img_bhwc, dim=-1).values
            cmin = torch.min(img_bhwc, dim=-1).values
            chroma = cmax - cmin

            white_thr = float(self.config.get("crypto.spot_white_thr", 0.90))
            black_thr = float(self.config.get("crypto.spot_black_thr", 0.08))
            chroma_thr = float(self.config.get("crypto.spot_chroma_thr", 0.10))

            p_white = torch.relu(lum - white_thr) * torch.relu(chroma_thr - chroma)
            p_black = torch.relu(black_thr - lum) * torch.relu(chroma_thr - chroma)
            p = p_white + p_black

            if mask_bhw is None:
                return p.mean()
            denom = torch.clamp(mask_bhw.mean(), min=1e-6)
            return (p * mask_bhw).mean() / denom

        def _highlight_guard_loss_bhwc(
            self,
            pred_bhwc,
            ref_bhwc=None,
            mask_bhw=None,
            hard_thr=None,
            use_ref=None,
            ref_margin=None,
        ):
            """Penalize face highlights that exceed source/teacher luminance bounds."""
            pred_y = self._bgr_to_ycbcr_bhwc(pred_bhwc)[..., 0]
            if hard_thr is None:
                hard_thr = float(self.config.get("crypto.highlight_hard_thr", 0.88))
            else:
                hard_thr = float(hard_thr)
            hard_thr = min(max(hard_thr, 0.0), 1.0)

            upper = torch.full_like(pred_y, hard_thr)
            if use_ref is None:
                use_ref = bool(self.config.get("crypto.highlight_use_ref", True))
            if ref_bhwc is not None and bool(use_ref):
                if ref_bhwc.shape[0] != pred_bhwc.shape[0]:
                    if ref_bhwc.shape[0] == 1:
                        ref_bhwc = ref_bhwc.expand(pred_bhwc.shape[0], -1, -1, -1)
                    else:
                        reps = (pred_bhwc.shape[0] // ref_bhwc.shape[0]) + 1
                        ref_bhwc = ref_bhwc.repeat(reps, 1, 1, 1)[: pred_bhwc.shape[0]]
                ref_y = self._bgr_to_ycbcr_bhwc(ref_bhwc)[..., 0]
                if ref_margin is None:
                    ref_margin = float(self.config.get("crypto.highlight_ref_margin", 0.035))
                else:
                    ref_margin = float(ref_margin)
                if bool(self.config.get("crypto.highlight_ref_as_ceiling", True)):
                    upper = torch.minimum(upper, ref_y + ref_margin)
                else:
                    upper = torch.maximum(upper, ref_y + ref_margin)

            excess = torch.relu(pred_y - upper)
            if bool(self.config.get("crypto.highlight_square", True)):
                penalty = excess * excess
            else:
                penalty = excess

            peak = torch.relu(pred_y - upper)
            coverage = (pred_y > upper).float()
            if mask_bhw is None:
                return penalty.mean(), peak.mean().detach(), coverage.mean().detach()

            m = torch.clamp(mask_bhw.float(), min=0.0, max=1.0)
            denom = torch.clamp(m.mean(), min=1e-6)
            loss = (penalty * m).mean() / denom
            metric_peak = (peak * m).mean() / denom
            metric_coverage = (coverage * m).mean() / denom
            return loss, metric_peak.detach(), metric_coverage.detach()

        def _dark_shift_penalty_bhwc(self, pred_bhwc, ref_bhwc, mask_bhw=None, margin=0.06):
            """Penalize over-darkening relative to a reference image."""
            lum_pred = pred_bhwc.mean(dim=-1)
            lum_ref = ref_bhwc.mean(dim=-1)
            p = torch.relu((lum_ref - lum_pred) - float(margin))
            if mask_bhw is None:
                return p.mean()
            denom = torch.clamp(mask_bhw.mean(), min=1e-6)
            return (p * mask_bhw).mean() / denom

        def _bgr_to_ycbcr_bhwc(self, img_bhwc):
            """Convert normalized BGR image [0,1] to YCbCr-like channels (BHWC)."""
            rgb = img_bhwc[..., [2, 1, 0]]
            r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
            y = 0.299 * r + 0.587 * g + 0.114 * b
            cb = (b - y) * 0.564 + 0.5
            cr = (r - y) * 0.713 + 0.5
            return torch.stack([y, cb, cr], dim=-1)

        def _skin_soft_mask_bhwc(self, img_bhwc, face_mask_bhw=None):
            """Build a soft skin prior mask in BHW from image statistics."""
            ycbcr = self._bgr_to_ycbcr_bhwc(img_bhwc)
            y, cb, cr = ycbcr[..., 0], ycbcr[..., 1], ycbcr[..., 2]
            rgb = img_bhwc[..., [2, 1, 0]]
            r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
            sat = torch.max(rgb, dim=-1).values - torch.min(rgb, dim=-1).values

            softness = float(self.config.get("crypto.skin_mask_softness", 24.0))
            softness = max(1.0, softness)

            def _band(x, lo, hi):
                return torch.sigmoid((x - lo) * softness) * torch.sigmoid((hi - x) * softness)

            cb_min = float(self.config.get("crypto.skin_cb_min", 0.30))
            cb_max = float(self.config.get("crypto.skin_cb_max", 0.56))
            cr_min = float(self.config.get("crypto.skin_cr_min", 0.52))
            cr_max = float(self.config.get("crypto.skin_cr_max", 0.74))
            y_min = float(self.config.get("crypto.skin_luma_min", 0.08))
            y_max = float(self.config.get("crypto.skin_luma_max", 0.95))
            sat_min = float(self.config.get("crypto.skin_sat_min", 0.02))

            mask = _band(cb, cb_min, cb_max)
            mask = mask * _band(cr, cr_min, cr_max)
            mask = mask * _band(y, y_min, y_max)
            mask = mask * torch.sigmoid((sat - sat_min) * softness)
            mask = mask * torch.sigmoid((r - g) * softness)
            mask = mask * torch.sigmoid((r - b) * softness)

            if face_mask_bhw is not None:
                mask = mask * torch.clamp(face_mask_bhw.float(), min=0.0, max=1.0)

            mask_erode_k = int(self.config.get("crypto.skin_mask_erode_k", 1))
            mask = self._erode_mask(mask, mask_erode_k)
            if mask is None:
                return None

            mask_blur_k = int(self.config.get("crypto.skin_mask_blur_k", 3))
            if mask_blur_k > 1:
                k = mask_blur_k if mask_blur_k % 2 == 1 else mask_blur_k + 1
                sigma = float(self.config.get("crypto.skin_mask_blur_sigma", 1.0))
                mask = gaussian_blur2d(mask.unsqueeze(1), (k, k), (sigma, sigma)).squeeze(1)
            return torch.clamp(mask, min=0.0, max=1.0)

        def _masked_channel_moments_bhwc(self, x_bhwc, mask_bhw):
            """Return per-channel mean/std under a soft BHW mask."""
            m = mask_bhw.unsqueeze(-1)
            denom = torch.clamp(m.sum(dim=(1, 2)), min=1e-6)
            mean = (x_bhwc * m).sum(dim=(1, 2)) / denom
            var = ((x_bhwc - mean[:, None, None, :]) ** 2 * m).sum(dim=(1, 2)) / denom
            std = torch.sqrt(torch.clamp(var, min=1e-6))
            return mean, std

        def _skin_tone_consistency_loss_bhwc(self, pred_bhwc, ref_bhwc, face_mask_bhw=None):
            """
            Keep encrypted skin statistics close to reference skin statistics.
            This suppresses "oil-paint / dark patch" collapse while preserving target identity pull.
            """
            zero = torch.tensor(0.0, device=pred_bhwc.device)
            if face_mask_bhw is None:
                return zero, zero, zero, zero

            skin_ref = self._skin_soft_mask_bhwc(ref_bhwc, face_mask_bhw)
            if skin_ref is None:
                return zero, zero, zero, zero

            use_pred = bool(self.config.get("crypto.skin_mask_use_pred", True))
            skin_mask = skin_ref
            if use_pred:
                skin_pred = self._skin_soft_mask_bhwc(pred_bhwc, face_mask_bhw)
                if skin_pred is not None:
                    pred_mix = float(self.config.get("crypto.skin_mask_pred_mix", 0.20))
                    pred_mix = min(max(pred_mix, 0.0), 0.8)
                    skin_mask = torch.clamp((1.0 - pred_mix) * skin_ref + pred_mix * skin_pred, min=0.0, max=1.0)

            min_cov = float(self.config.get("crypto.skin_mask_min_coverage", 0.02))
            if float(skin_mask.mean().detach().item()) < min_cov:
                skin_mask = torch.clamp(face_mask_bhw.float(), min=0.0, max=1.0)

            pred_ycc = self._bgr_to_ycbcr_bhwc(pred_bhwc)
            ref_ycc = self._bgr_to_ycbcr_bhwc(ref_bhwc)
            mean_p, std_p = self._masked_channel_moments_bhwc(pred_ycc, skin_mask)
            mean_r, std_r = self._masked_channel_moments_bhwc(ref_ycc, skin_mask)

            luma_gap = torch.mean(torch.abs(mean_p[:, 0] - mean_r[:, 0]) + torch.abs(std_p[:, 0] - std_r[:, 0]))
            chroma_gap = torch.mean(
                torch.abs(mean_p[:, 1:] - mean_r[:, 1:]) + 0.5 * torch.abs(std_p[:, 1:] - std_r[:, 1:])
            )
            w_luma = float(self.config.get("crypto.skin_luma_weight", 1.0))
            w_chroma = float(self.config.get("crypto.skin_chroma_weight", 0.8))
            loss_skin = w_luma * luma_gap + w_chroma * chroma_gap
            skin_cov = skin_mask.mean()
            return loss_skin, luma_gap.detach(), chroma_gap.detach(), skin_cov.detach()

        def _red_cast_balance_loss_bhwc(self, pred_bhwc, ref_bhwc, mask_bhw=None):
            """
            Penalize red-channel over-cast (R-G / R-B excess) under a face mask.
            This directly suppresses late-stage reddish drift without forcing a full
            color match on all channels.
            """
            zero = torch.tensor(0.0, device=pred_bhwc.device)
            if mask_bhw is None:
                return zero, zero, zero

            m = torch.clamp(mask_bhw.float(), min=0.0, max=1.0)
            denom = torch.clamp(m.sum(dim=(1, 2)), min=1e-6)

            pred_rgb = pred_bhwc[..., [2, 1, 0]]
            ref_rgb = ref_bhwc[..., [2, 1, 0]]

            pred_rg = pred_rgb[..., 0] - pred_rgb[..., 1]
            pred_rb = pred_rgb[..., 0] - pred_rgb[..., 2]
            ref_rg = ref_rgb[..., 0] - ref_rgb[..., 1]
            ref_rb = ref_rgb[..., 0] - ref_rgb[..., 2]

            margin = float(self.config.get("crypto.red_balance_margin", 0.008))
            margin = max(0.0, margin)


            excess_rg = torch.clamp(pred_rg - ref_rg - margin, min=0.0)
            excess_rb = torch.clamp(pred_rb - ref_rb - margin, min=0.0)
            loss_rg = (excess_rg * m).sum(dim=(1, 2)) / denom
            loss_rb = (excess_rb * m).sum(dim=(1, 2)) / denom
            loss = (loss_rg + loss_rb).mean()

            metric_rg = (((pred_rg - ref_rg) * m).sum(dim=(1, 2)) / denom).mean().detach()
            metric_rb = (((pred_rb - ref_rb) * m).sum(dim=(1, 2)) / denom).mean().detach()
            return loss, metric_rg, metric_rb

        def _chroma_anchor_loss_bhwc(
            self,
            pred_bhwc,
            ref_bhwc,
            mask_bhw=None,
            include_luma=False,
            chroma_margin=None,
            luma_margin=None,
        ):
            """Symmetric YCbCr color anchor for suppressing red/blue/yellow drift."""
            zero = torch.tensor(0.0, device=pred_bhwc.device)
            if ref_bhwc is None or mask_bhw is None:
                return zero, zero, zero

            ref_bhwc = self._match_batch_bhwc(ref_bhwc, pred_bhwc.shape[0])
            if ref_bhwc is None:
                return zero, zero, zero

            lowpass_k = int(self.config.get("crypto.chroma_anchor_lowpass_k", 1))
            if lowpass_k > 1:
                pred_bhwc = self._lowpass_bhwc(pred_bhwc, lowpass_k)
                ref_bhwc = self._lowpass_bhwc(ref_bhwc, lowpass_k)

            m = torch.clamp(mask_bhw.float(), min=0.0, max=1.0)
            denom = torch.clamp(m.sum(dim=(1, 2)), min=1e-6)
            pred_ycc = self._bgr_to_ycbcr_bhwc(pred_bhwc)
            ref_ycc = self._bgr_to_ycbcr_bhwc(ref_bhwc)

            if chroma_margin is None:
                chroma_margin = float(self.config.get("crypto.chroma_anchor_margin", 0.010))
            chroma_margin = max(float(chroma_margin), 0.0)
            chroma_delta = torch.abs(pred_ycc[..., 1:] - ref_ycc[..., 1:])
            chroma_pixel = torch.relu(chroma_delta - chroma_margin)
            chroma_loss = (chroma_pixel * m.unsqueeze(-1)).sum(dim=(1, 2, 3)) / torch.clamp(2.0 * denom.squeeze(-1), min=1e-6)
            chroma_loss = chroma_loss.mean()

            mean_p, std_p = self._masked_channel_moments_bhwc(pred_ycc, m)
            mean_r, std_r = self._masked_channel_moments_bhwc(ref_ycc, m)
            chroma_moment = torch.mean(
                torch.abs(mean_p[:, 1:] - mean_r[:, 1:])
                + 0.5 * torch.abs(std_p[:, 1:] - std_r[:, 1:])
            )
            moment_w = float(self.config.get("crypto.chroma_anchor_moment_weight", 0.50))
            loss = chroma_loss + max(moment_w, 0.0) * chroma_moment

            luma_gap = torch.mean(torch.abs(mean_p[:, 0] - mean_r[:, 0]) + 0.5 * torch.abs(std_p[:, 0] - std_r[:, 0]))
            if include_luma:
                if luma_margin is None:
                    luma_margin = float(self.config.get("crypto.chroma_anchor_luma_margin", 0.035))
                luma_margin = max(float(luma_margin), 0.0)
                luma_w = float(self.config.get("crypto.chroma_anchor_luma_weight", 0.35))
                loss = loss + max(luma_w, 0.0) * torch.relu(luma_gap - luma_margin)

            chroma_gap = torch.mean(torch.abs(mean_p[:, 1:] - mean_r[:, 1:]))
            return loss, chroma_gap.detach(), luma_gap.detach()

        def _color_outlier_loss_bhwc(
            self,
            pred_bhwc,
            ref_bhwc,
            mask_bhw=None,
            luma_margin=None,
            chroma_margin=None,
        ):
            """Pixel-local YCbCr outlier guard for blue/black/red blotches."""
            zero = torch.tensor(0.0, device=pred_bhwc.device)
            if ref_bhwc is None or mask_bhw is None:
                return zero, zero

            ref_bhwc = self._match_batch_bhwc(ref_bhwc, pred_bhwc.shape[0])
            if ref_bhwc is None:
                return zero, zero

            lowpass_k = int(self.config.get("crypto.color_outlier_lowpass_k", 1))
            if lowpass_k > 1:
                pred_bhwc = self._lowpass_bhwc(pred_bhwc, lowpass_k)
                ref_bhwc = self._lowpass_bhwc(ref_bhwc, lowpass_k)

            if luma_margin is None:
                luma_margin = float(self.config.get("crypto.color_outlier_luma_margin", 0.050))
            if chroma_margin is None:
                chroma_margin = float(self.config.get("crypto.color_outlier_chroma_margin", 0.018))
            luma_margin = max(float(luma_margin), 0.0)
            chroma_margin = max(float(chroma_margin), 0.0)

            m = torch.clamp(mask_bhw.float(), min=0.0, max=1.0)
            denom = torch.clamp(m.sum(dim=(1, 2)), min=1e-6)
            pred_ycc = self._bgr_to_ycbcr_bhwc(pred_bhwc)
            ref_ycc = self._bgr_to_ycbcr_bhwc(ref_bhwc)

            luma_delta = torch.abs(pred_ycc[..., 0] - ref_ycc[..., 0])
            chroma_delta = torch.abs(pred_ycc[..., 1:] - ref_ycc[..., 1:])
            luma_penalty = torch.relu(luma_delta - luma_margin)
            chroma_penalty = torch.relu(chroma_delta - chroma_margin)
            if bool(self.config.get("crypto.color_outlier_square", True)):
                luma_penalty = luma_penalty * luma_penalty
                chroma_penalty = chroma_penalty * chroma_penalty

            luma_loss = (luma_penalty * m).sum(dim=(1, 2)) / denom
            chroma_loss = (chroma_penalty * m.unsqueeze(-1)).sum(dim=(1, 2, 3)) / torch.clamp(2.0 * denom, min=1e-6)
            luma_w = max(float(self.config.get("crypto.color_outlier_luma_weight", 1.0)), 0.0)
            chroma_w = max(float(self.config.get("crypto.color_outlier_chroma_weight", 1.35)), 0.0)
            loss = (luma_w * luma_loss + chroma_w * chroma_loss).mean()

            luma_gap = ((luma_delta * m).sum(dim=(1, 2)) / denom).mean()
            chroma_gap = (
                (chroma_delta * m.unsqueeze(-1)).sum(dim=(1, 2, 3)) / torch.clamp(2.0 * denom, min=1e-6)
            ).mean()
            metric_gap = (luma_gap + chroma_gap).detach()
            return loss, metric_gap

        def _patch_artifact_loss_bhwc(
            self,
            pred_bhwc,
            ref_bhwc,
            mask_bhw=None,
            luma_margin=None,
            residual_grad_margin=None,
            grad_margin=None,
        ):
            """Guard broad oil-paint patches that color/highlight checks can miss."""
            zero = torch.tensor(0.0, device=pred_bhwc.device, dtype=pred_bhwc.dtype)
            if ref_bhwc is None or mask_bhw is None:
                return zero, zero, zero

            ref_bhwc = self._match_batch_bhwc(ref_bhwc, pred_bhwc.shape[0])
            if ref_bhwc is None:
                return zero, zero, zero

            m = torch.clamp(mask_bhw.float(), min=0.0, max=1.0)
            if m.shape[0] != pred_bhwc.shape[0]:
                if m.shape[0] == 1:
                    m = m.expand(pred_bhwc.shape[0], -1, -1)
                else:
                    reps = (pred_bhwc.shape[0] // m.shape[0]) + 1
                    m = m.repeat(reps, 1, 1)[: pred_bhwc.shape[0]]

            pred_y = self._bgr_to_ycbcr_bhwc(pred_bhwc)[..., 0]
            ref_y = self._bgr_to_ycbcr_bhwc(ref_bhwc)[..., 0]
            lowpass_k = int(self.config.get("crypto.patch_guard_lowpass_k", 9))
            if lowpass_k > 1:
                pred_lp = self._lowpass_bhwc(pred_y.unsqueeze(-1), lowpass_k)[..., 0]
                ref_lp = self._lowpass_bhwc(ref_y.unsqueeze(-1), lowpass_k)[..., 0]
            else:
                pred_lp = pred_y
                ref_lp = ref_y

            if luma_margin is None:
                luma_margin = float(self.config.get("crypto.patch_guard_luma_margin", 0.070))
            if residual_grad_margin is None:
                residual_grad_margin = float(self.config.get("crypto.patch_guard_residual_grad_margin", 0.006))
            if grad_margin is None:
                grad_margin = float(self.config.get("crypto.patch_guard_grad_margin", 0.010))
            luma_margin = max(float(luma_margin), 0.0)
            residual_grad_margin = max(float(residual_grad_margin), 0.0)
            grad_margin = max(float(grad_margin), 0.0)
            square = bool(self.config.get("crypto.patch_guard_square", True))

            def _masked_mean(x, mask):
                denom = torch.clamp(mask.sum(dim=(1, 2)), min=1e-6)
                return ((x * mask).sum(dim=(1, 2)) / denom).mean()

            luma_delta = torch.abs(pred_lp - ref_lp)
            luma_pen = torch.relu(luma_delta - luma_margin)
            if square:
                luma_pen = luma_pen * luma_pen
            luma_loss = _masked_mean(luma_pen, m)

            residual = pred_lp - ref_lp
            dx_mask = m[:, :, 1:] * m[:, :, :-1]
            dy_mask = m[:, 1:, :] * m[:, :-1, :]
            dx_res = torch.abs(residual[:, :, 1:] - residual[:, :, :-1])
            dy_res = torch.abs(residual[:, 1:, :] - residual[:, :-1, :])
            dx_res_pen = torch.relu(dx_res - residual_grad_margin)
            dy_res_pen = torch.relu(dy_res - residual_grad_margin)

            pred_dx = torch.abs(pred_y[:, :, 1:] - pred_y[:, :, :-1])
            ref_dx = torch.abs(ref_y[:, :, 1:] - ref_y[:, :, :-1])
            pred_dy = torch.abs(pred_y[:, 1:, :] - pred_y[:, :-1, :])
            ref_dy = torch.abs(ref_y[:, 1:, :] - ref_y[:, :-1, :])
            grad_ref_scale = max(float(self.config.get("crypto.patch_guard_grad_ref_scale", 1.20)), 0.0)
            dx_grad_pen = torch.relu(pred_dx - grad_ref_scale * ref_dx - grad_margin)
            dy_grad_pen = torch.relu(pred_dy - grad_ref_scale * ref_dy - grad_margin)
            if square:
                dx_res_pen = dx_res_pen * dx_res_pen
                dy_res_pen = dy_res_pen * dy_res_pen
                dx_grad_pen = dx_grad_pen * dx_grad_pen
                dy_grad_pen = dy_grad_pen * dy_grad_pen

            res_grad_loss = 0.5 * (_masked_mean(dx_res_pen, dx_mask) + _masked_mean(dy_res_pen, dy_mask))
            grad_loss = 0.5 * (_masked_mean(dx_grad_pen, dx_mask) + _masked_mean(dy_grad_pen, dy_mask))

            luma_w = max(float(self.config.get("crypto.patch_guard_luma_weight", 0.45)), 0.0)
            res_w = max(float(self.config.get("crypto.patch_guard_residual_grad_weight", 1.20)), 0.0)
            grad_w = max(float(self.config.get("crypto.patch_guard_grad_weight", 0.80)), 0.0)
            loss = luma_w * luma_loss + res_w * res_grad_loss + grad_w * grad_loss

            metric_luma = _masked_mean(luma_delta, m).detach()
            dx_res_metric = torch.relu(dx_res - residual_grad_margin)
            dy_res_metric = torch.relu(dy_res - residual_grad_margin)
            dx_grad_metric = torch.relu(pred_dx - ref_dx)
            dy_grad_metric = torch.relu(pred_dy - ref_dy)
            metric_grad = 0.25 * (
                _masked_mean(dx_res_metric, dx_mask)
                + _masked_mean(dy_res_metric, dy_mask)
                + _masked_mean(dx_grad_metric, dx_mask)
                + _masked_mean(dy_grad_metric, dy_mask)
            )
            return loss, metric_luma, metric_grad.detach()

        def _structural_artifact_loss_bhwc(
            self,
            pred_bhwc,
            ref_bhwc,
            mask_bhw=None,
            luma_margin=None,
            grad_margin=None,
            edge_margin=None,
        ):
            """Guard structure-level C artifacts: melted jaw/eyes and missing facial edges."""
            zero = torch.tensor(0.0, device=pred_bhwc.device, dtype=pred_bhwc.dtype)
            if ref_bhwc is None or mask_bhw is None:
                return zero, zero, zero, zero

            ref_bhwc = self._match_batch_bhwc(ref_bhwc, pred_bhwc.shape[0])
            if ref_bhwc is None:
                return zero, zero, zero, zero

            m = torch.clamp(mask_bhw.float(), min=0.0, max=1.0)
            if m.shape[0] != pred_bhwc.shape[0]:
                if m.shape[0] == 1:
                    m = m.expand(pred_bhwc.shape[0], -1, -1)
                else:
                    reps = (pred_bhwc.shape[0] // m.shape[0]) + 1
                    m = m.repeat(reps, 1, 1)[: pred_bhwc.shape[0]]

            pred_y = self._bgr_to_ycbcr_bhwc(pred_bhwc)[..., 0]
            ref_y = self._bgr_to_ycbcr_bhwc(ref_bhwc)[..., 0]

            lowpass_k = int(self.config.get("crypto.struct_guard_lowpass_k", 13))
            if lowpass_k > 1:
                pred_lp = self._lowpass_bhwc(pred_y.unsqueeze(-1), lowpass_k)[..., 0]
                ref_lp = self._lowpass_bhwc(ref_y.unsqueeze(-1), lowpass_k)[..., 0]
            else:
                pred_lp = pred_y
                ref_lp = ref_y

            if luma_margin is None:
                luma_margin = float(self.config.get("crypto.struct_guard_luma_margin", 0.040))
            if grad_margin is None:
                grad_margin = float(self.config.get("crypto.struct_guard_grad_margin", 0.010))
            if edge_margin is None:
                edge_margin = float(self.config.get("crypto.struct_guard_edge_margin", 0.006))
            luma_margin = max(float(luma_margin), 0.0)
            grad_margin = max(float(grad_margin), 0.0)
            edge_margin = max(float(edge_margin), 0.0)
            square = bool(self.config.get("crypto.struct_guard_square", True))

            def _masked_mean(x, mask):
                denom = torch.clamp(mask.sum(dim=(1, 2)), min=1e-6)
                return ((x * mask).sum(dim=(1, 2)) / denom).mean()

            luma_delta = torch.abs(pred_lp - ref_lp)
            luma_pen = torch.relu(luma_delta - luma_margin)

            dx_mask = m[:, :, 1:] * m[:, :, :-1]
            dy_mask = m[:, 1:, :] * m[:, :-1, :]
            pred_dx = torch.abs(pred_y[:, :, 1:] - pred_y[:, :, :-1])
            ref_dx = torch.abs(ref_y[:, :, 1:] - ref_y[:, :, :-1])
            pred_dy = torch.abs(pred_y[:, 1:, :] - pred_y[:, :-1, :])
            ref_dy = torch.abs(ref_y[:, 1:, :] - ref_y[:, :-1, :])

            dx_grad_delta = torch.abs(pred_dx - ref_dx)
            dy_grad_delta = torch.abs(pred_dy - ref_dy)
            dx_grad_pen = torch.relu(dx_grad_delta - grad_margin)
            dy_grad_pen = torch.relu(dy_grad_delta - grad_margin)


            dx_missing = torch.relu(ref_dx - pred_dx - edge_margin)
            dy_missing = torch.relu(ref_dy - pred_dy - edge_margin)

            if square:
                luma_pen = luma_pen * luma_pen
                dx_grad_pen = dx_grad_pen * dx_grad_pen
                dy_grad_pen = dy_grad_pen * dy_grad_pen
                dx_missing = dx_missing * dx_missing
                dy_missing = dy_missing * dy_missing

            luma_loss = _masked_mean(luma_pen, m)
            grad_loss = 0.5 * (_masked_mean(dx_grad_pen, dx_mask) + _masked_mean(dy_grad_pen, dy_mask))
            edge_loss = 0.5 * (_masked_mean(dx_missing, dx_mask) + _masked_mean(dy_missing, dy_mask))

            luma_w = max(float(self.config.get("crypto.struct_guard_luma_weight", 0.35)), 0.0)
            grad_w = max(float(self.config.get("crypto.struct_guard_grad_weight", 1.10)), 0.0)
            edge_w = max(float(self.config.get("crypto.struct_guard_edge_weight", 0.85)), 0.0)
            loss = luma_w * luma_loss + grad_w * grad_loss + edge_w * edge_loss

            metric_luma = _masked_mean(luma_delta, m).detach()
            metric_grad = 0.5 * (
                _masked_mean(dx_grad_delta, dx_mask) + _masked_mean(dy_grad_delta, dy_mask)
            )
            metric_edge = 0.5 * (
                _masked_mean(torch.relu(ref_dx - pred_dx), dx_mask)
                + _masked_mean(torch.relu(ref_dy - pred_dy), dy_mask)
            )
            return loss, metric_luma, metric_grad.detach(), metric_edge.detach()

        def _build_feature_focus_mask(self, face_mask_bhw):
            """
            Build a soft key-feature mask (eyes/nose/mouth) inside current face region.
            This guides identity-critical facial details without touching head geometry.
            """
            if face_mask_bhw is None:
                return None
            m = torch.clamp(face_mask_bhw.float(), min=0.0, max=1.0)
            if m.dim() != 3:
                return None

            B, H, W = m.shape
            yy_full = torch.arange(H, device=m.device, dtype=torch.float32).view(H, 1)
            xx_full = torch.arange(W, device=m.device, dtype=torch.float32).view(1, W)


            eye_y = float(self.config.get("crypto.feature_eye_y", 0.42))
            eye_dx = float(self.config.get("crypto.feature_eye_dx", 0.16))
            nose_y = float(self.config.get("crypto.feature_nose_y", 0.57))
            mouth_y = float(self.config.get("crypto.feature_mouth_y", 0.73))


            eye_sx = float(self.config.get("crypto.feature_eye_sx", 0.12))
            eye_sy = float(self.config.get("crypto.feature_eye_sy", 0.08))
            nose_sx = float(self.config.get("crypto.feature_nose_sx", 0.10))
            nose_sy = float(self.config.get("crypto.feature_nose_sy", 0.12))
            mouth_sx = float(self.config.get("crypto.feature_mouth_sx", 0.17))
            mouth_sy = float(self.config.get("crypto.feature_mouth_sy", 0.09))


            w_eye = float(self.config.get("crypto.feature_eye_w", 1.0))
            w_nose = float(self.config.get("crypto.feature_nose_w", 0.9))
            w_mouth = float(self.config.get("crypto.feature_mouth_w", 1.1))
            w_eye = max(0.0, w_eye)
            w_nose = max(0.0, w_nose)
            w_mouth = max(0.0, w_mouth)

            def _gaussian2d(x_rel, y_rel, cx, cy, sx, sy):
                sx = max(float(sx), 1e-3)
                sy = max(float(sy), 1e-3)
                dx2 = ((x_rel - float(cx)) / sx) ** 2
                dy2 = ((y_rel - float(cy)) / sy) ** 2
                return torch.exp(-0.5 * (dx2 + dy2))

            out = torch.zeros_like(m)
            for b in range(B):
                ys, xs = torch.where(m[b] > 0.5)
                if ys.numel() < 10:
                    out[b] = m[b]
                    continue

                y0, y1 = ys.min().item(), ys.max().item()
                x0, x1 = xs.min().item(), xs.max().item()
                h = max(y1 - y0 + 1, 1)
                w = max(x1 - x0 + 1, 1)

                x_rel = (xx_full - float(x0)) / float(w)
                y_rel = (yy_full - float(y0)) / float(h)

                eye_l = _gaussian2d(x_rel, y_rel, 0.5 - eye_dx, eye_y, eye_sx, eye_sy)
                eye_r = _gaussian2d(x_rel, y_rel, 0.5 + eye_dx, eye_y, eye_sx, eye_sy)
                eye = torch.maximum(eye_l, eye_r)
                nose = _gaussian2d(x_rel, y_rel, 0.5, nose_y, nose_sx, nose_sy)
                mouth = _gaussian2d(x_rel, y_rel, 0.5, mouth_y, mouth_sx, mouth_sy)

                comp = w_eye * eye + w_nose * nose + w_mouth * mouth
                comp = torch.clamp(comp, min=0.0, max=1.0)
                out[b] = comp * m[b]

            mask_erode_k = int(self.config.get("crypto.feature_mask_erode_k", 0))
            out = self._erode_mask(out, mask_erode_k)
            if out is None:
                return None

            mask_blur_k = int(self.config.get("crypto.feature_mask_blur_k", 5))
            if mask_blur_k > 1:
                k = mask_blur_k if mask_blur_k % 2 == 1 else mask_blur_k + 1
                sigma = float(self.config.get("crypto.feature_mask_blur_sigma", 1.2))
                out = gaussian_blur2d(out.unsqueeze(1), (k, k), (sigma, sigma)).squeeze(1)

            mask_pow = float(self.config.get("crypto.feature_mask_gamma", 1.0))
            mask_pow = min(max(mask_pow, 0.5), 3.0)
            if abs(mask_pow - 1.0) > 1e-6:
                out = torch.clamp(out, min=0.0, max=1.0).pow(mask_pow)


            feature_min_cov = float(self.config.get("crypto.feature_min_coverage", 0.10))
            feature_min_cov = min(max(feature_min_cov, 0.01), 0.60)
            if feature_min_cov > 0.0:
                cov = float(out.mean().detach().item())
                if cov < feature_min_cov:
                    base_blend = float(self.config.get("crypto.feature_min_blend", 0.35))
                    base_blend = min(max(base_blend, 0.0), 1.0)

                    deficit = min(max((feature_min_cov - cov) / max(feature_min_cov, 1e-6), 0.0), 1.0)
                    blend = min(max(base_blend, deficit), 1.0)
                    out = (1.0 - blend) * out + blend * m

            return torch.clamp(out, min=0.0, max=1.0)

        def _build_eye_focus_mask(self, face_mask_bhw):
            """
            Build a soft eye-region mask inside the current face region.
            Used by S2 eye compensation to suppress dark/bright artifacts around eyes.
            """
            if face_mask_bhw is None:
                return None
            m = torch.clamp(face_mask_bhw.float(), min=0.0, max=1.0)
            if m.dim() != 3:
                return None

            B, H, W = m.shape
            yy_full = torch.arange(H, device=m.device, dtype=torch.float32).view(H, 1)
            xx_full = torch.arange(W, device=m.device, dtype=torch.float32).view(1, W)

            eye_y = float(self.config.get("crypto.eye_y", 0.42))
            eye_dx = float(self.config.get("crypto.eye_dx", 0.16))
            eye_sx = float(self.config.get("crypto.eye_sx", 0.11))
            eye_sy = float(self.config.get("crypto.eye_sy", 0.08))

            def _gaussian2d(x_rel, y_rel, cx, cy, sx, sy):
                sx = max(float(sx), 1e-3)
                sy = max(float(sy), 1e-3)
                dx2 = ((x_rel - float(cx)) / sx) ** 2
                dy2 = ((y_rel - float(cy)) / sy) ** 2
                return torch.exp(-0.5 * (dx2 + dy2))

            out = torch.zeros_like(m)
            for b in range(B):
                ys, xs = torch.where(m[b] > 0.5)
                if ys.numel() < 10:
                    out[b] = m[b]
                    continue

                y0, y1 = ys.min().item(), ys.max().item()
                x0, x1 = xs.min().item(), xs.max().item()
                h = max(y1 - y0 + 1, 1)
                w = max(x1 - x0 + 1, 1)

                x_rel = (xx_full - float(x0)) / float(w)
                y_rel = (yy_full - float(y0)) / float(h)

                eye_l = _gaussian2d(x_rel, y_rel, 0.5 - eye_dx, eye_y, eye_sx, eye_sy)
                eye_r = _gaussian2d(x_rel, y_rel, 0.5 + eye_dx, eye_y, eye_sx, eye_sy)
                comp = torch.clamp(torch.maximum(eye_l, eye_r), min=0.0, max=1.0)
                out[b] = comp * m[b]

            mask_erode_k = int(self.config.get("crypto.eye_mask_erode_k", 0))
            out = self._erode_mask(out, mask_erode_k)
            if out is None:
                return None

            mask_blur_k = int(self.config.get("crypto.eye_mask_blur_k", 7))
            if mask_blur_k > 1:
                k = mask_blur_k if mask_blur_k % 2 == 1 else mask_blur_k + 1
                sigma = float(self.config.get("crypto.eye_mask_blur_sigma", 1.2))
                out = gaussian_blur2d(out.unsqueeze(1), (k, k), (sigma, sigma)).squeeze(1)

            return torch.clamp(out, min=0.0, max=1.0)

        def _build_oral_focus_mask(self, face_mask_bhw):
            """
            Build a soft mouth/chin focus mask inside the current face region.
            Used by S4 compensation to suppress dark/spot artifacts around oral area.
            """
            if face_mask_bhw is None:
                return None
            m = torch.clamp(face_mask_bhw.float(), min=0.0, max=1.0)
            if m.dim() != 3:
                return None

            B, H, W = m.shape
            yy_full = torch.arange(H, device=m.device, dtype=torch.float32).view(H, 1)
            xx_full = torch.arange(W, device=m.device, dtype=torch.float32).view(1, W)

            oral_y = float(self.config.get("crypto.oral_y", 0.72))
            oral_sx = float(self.config.get("crypto.oral_sx", 0.16))
            oral_sy = float(self.config.get("crypto.oral_sy", 0.10))
            chin_y = float(self.config.get("crypto.oral_chin_y", 0.86))
            chin_sx = float(self.config.get("crypto.oral_chin_sx", 0.20))
            chin_sy = float(self.config.get("crypto.oral_chin_sy", 0.08))

            def _gaussian2d(x_rel, y_rel, cx, cy, sx, sy):
                sx = max(float(sx), 1e-3)
                sy = max(float(sy), 1e-3)
                dx2 = ((x_rel - float(cx)) / sx) ** 2
                dy2 = ((y_rel - float(cy)) / sy) ** 2
                return torch.exp(-0.5 * (dx2 + dy2))

            out = torch.zeros_like(m)
            for b in range(B):
                ys, xs = torch.where(m[b] > 0.5)
                if ys.numel() < 10:
                    out[b] = m[b]
                    continue

                y0, y1 = ys.min().item(), ys.max().item()
                x0, x1 = xs.min().item(), xs.max().item()
                h = max(y1 - y0 + 1, 1)
                w = max(x1 - x0 + 1, 1)

                x_rel = (xx_full - float(x0)) / float(w)
                y_rel = (yy_full - float(y0)) / float(h)

                mouth = _gaussian2d(x_rel, y_rel, 0.5, oral_y, oral_sx, oral_sy)
                chin = _gaussian2d(x_rel, y_rel, 0.5, chin_y, chin_sx, chin_sy)
                comp = torch.clamp(torch.maximum(mouth, chin), min=0.0, max=1.0)
                out[b] = comp * m[b]

            mask_erode_k = int(self.config.get("crypto.oral_mask_erode_k", 0))
            out = self._erode_mask(out, mask_erode_k)
            if out is None:
                return None

            mask_blur_k = int(self.config.get("crypto.oral_mask_blur_k", 9))
            if mask_blur_k > 1:
                k = mask_blur_k if mask_blur_k % 2 == 1 else mask_blur_k + 1
                sigma = float(self.config.get("crypto.oral_mask_blur_sigma", 1.2))
                out = gaussian_blur2d(out.unsqueeze(1), (k, k), (sigma, sigma)).squeeze(1)

            return torch.clamp(out, min=0.0, max=1.0)

        def _grad_match_loss_bhwc(self, pred_bhwc, ref_bhwc, mask_bhw=None):
            """Match image first-order gradients to suppress stripe/dotted artifacts."""
            pdh = pred_bhwc[:, 1:, :, :] - pred_bhwc[:, :-1, :, :]
            pdw = pred_bhwc[:, :, 1:, :] - pred_bhwc[:, :, :-1, :]
            rdh = ref_bhwc[:, 1:, :, :] - ref_bhwc[:, :-1, :, :]
            rdw = ref_bhwc[:, :, 1:, :] - ref_bhwc[:, :, :-1, :]

            if mask_bhw is not None:
                mh = (mask_bhw[:, 1:, :] * mask_bhw[:, :-1, :]).unsqueeze(-1)
                mw = (mask_bhw[:, :, 1:] * mask_bhw[:, :, :-1]).unsqueeze(-1)
                dh = torch.abs(pdh - rdh) * mh
                dw = torch.abs(pdw - rdw) * mw
                denom = torch.clamp(mh.mean() + mw.mean(), min=1e-6)
                return (dh.mean() + dw.mean()) / denom

            return torch.abs(pdh - rdh).mean() + torch.abs(pdw - rdw).mean()

        def _boundary_ring(self, mask_bhw, k=5):
            """Compute a thin ring around mask boundary for seam regularization."""
            if mask_bhw is None:
                return None
            if k is None or k <= 1:
                return mask_bhw
            if mask_bhw.dim() == 3:
                m = mask_bhw.unsqueeze(1)
            else:
                m = mask_bhw
            kernel = torch.ones((k, k), device=m.device)
            d = dilation(m, kernel)
            e = erosion(m, kernel)
            ring = torch.clamp(d - e, min=0.0, max=1.0)
            if mask_bhw.dim() == 3:
                ring = ring.squeeze(1)
            return ring

        def _get_teacher_reference(self, teacher_img, source_img, mask_bhw=None):
            """Build a supervision target between source A and teacher B."""
            if teacher_img is None:
                return None
            if not self.config.get("crypto.teacher_blend_source", False):
                return teacher_img

            alpha = float(self.config.get("crypto.teacher_blend_alpha", self.config.get("crypto.mid_alpha", 0.5)))
            alpha = max(0.0, min(1.0, alpha))

            src = source_img
            if src.shape[0] != teacher_img.shape[0]:
                if src.shape[0] == 1:
                    src = src.expand(teacher_img.shape[0], -1, -1, -1)
                else:
                    reps = (teacher_img.shape[0] // src.shape[0]) + 1
                    src = src.repeat(reps, 1, 1, 1)[:teacher_img.shape[0]]

            mixed = (1.0 - alpha) * src + alpha * teacher_img
            if mask_bhw is None:
                return mixed

            m = mask_bhw.unsqueeze(-1)
            return mixed * m + src * (1.0 - m)

        def _get_teacher_natural_reference(self, teacher_img, source_img, face_mask_bhw=None, branch="enc"):
            """Build a teacher-guided naturalness reference.

            Compared with `_get_teacher_reference`, this version is more conservative on the
            identity core and stronger on the transition ring / seam region, which helps the
            encrypted face look more realistic without over-copying teacher identity.
            """
            if teacher_img is None:
                return None

            teacher_ref = self._get_teacher_reference(teacher_img, source_img, face_mask_bhw)
            if teacher_ref is None:
                return None

            if face_mask_bhw is None:
                return teacher_ref

            regions = self._build_crypto_regions(face_mask_bhw, self.mask.get("full", None), branch=branch)
            core = regions.get("core", None)
            transition = regions.get("transition", None)
            nonface = regions.get("nonface", None)


            core_alpha = float(self.config.get("crypto.teacher_natural_core_alpha", 0.30))
            trans_alpha = float(self.config.get("crypto.teacher_natural_transition_alpha", 0.72))
            nonface_alpha = float(self.config.get("crypto.teacher_natural_nonface_alpha", 0.08))
            core_alpha = min(max(core_alpha, 0.0), 1.0)
            trans_alpha = min(max(trans_alpha, 0.0), 1.0)
            nonface_alpha = min(max(nonface_alpha, 0.0), 1.0)

            ref = source_img
            if ref.shape[0] != teacher_img.shape[0]:
                if ref.shape[0] == 1:
                    ref = ref.expand(teacher_img.shape[0], -1, -1, -1)
                else:
                    reps = (teacher_img.shape[0] // ref.shape[0]) + 1
                    ref = ref.repeat(reps, 1, 1, 1)[:teacher_img.shape[0]]

            if core is not None:
                core3 = core.unsqueeze(-1)
                ref = ref * (1.0 - core3) + ((1.0 - core_alpha) * source_img + core_alpha * teacher_ref) * core3
            if transition is not None:
                trans3 = transition.unsqueeze(-1)
                ref = ref * (1.0 - trans3) + ((1.0 - trans_alpha) * source_img + trans_alpha * teacher_ref) * trans3
            if nonface is not None:
                non3 = nonface.unsqueeze(-1)
                ref = ref * (1.0 - non3) + ((1.0 - nonface_alpha) * source_img + nonface_alpha * teacher_ref) * non3

            return torch.clamp(ref, 0.0, 1.0)

        def _get_boundary_reference(self, source_img, teacher_img=None, teacher_ref=None):
            """Pick boundary supervision reference to reduce seam artifacts and source leakage."""
            mode = str(self.config.get("crypto.boundary_ref", "auto")).lower()
            if mode == "source":
                ref = source_img
            elif mode == "teacher":
                ref = teacher_img if teacher_img is not None else source_img
            elif mode == "teacher_ref":
                ref = teacher_ref if teacher_ref is not None else source_img
            elif mode == "blend":
                alpha = float(self.config.get("crypto.boundary_blend_alpha", 0.5))
                alpha = max(0.0, min(1.0, alpha))
                t = teacher_ref if teacher_ref is not None else teacher_img
                if t is None:
                    ref = source_img
                else:
                    if source_img.shape[0] != t.shape[0]:
                        if source_img.shape[0] == 1:
                            src = source_img.expand(t.shape[0], -1, -1, -1)
                        else:
                            reps = (t.shape[0] // source_img.shape[0]) + 1
                            src = source_img.repeat(reps, 1, 1, 1)[:t.shape[0]]
                    else:
                        src = source_img
                    ref = (1.0 - alpha) * src + alpha * t
            else:

                ref = teacher_ref if teacher_ref is not None else (teacher_img if teacher_img is not None else source_img)
            return ref

        def _get_content_key(self, batch_size):
            """Generate key from content embeddings of A and B (mid identity)."""
            if self.arcface is None or self.mid_B_img is None:
                return None

            def to_rgb(img):
                return img[..., [2, 1, 0]]

            def prep(img, mask=None):
                return self._crop_face_for_arcface(img, mask)

            def ref_emb(img, mask=None):
                with torch.no_grad():
                    img_ref = img.detach()
                    mask_ref = mask.detach() if mask is not None else None
                    emb = self.arcface.get_emb(prep(to_rgb(img_ref), mask_ref))
                return emb.detach() if emb is not None else None


            use_batch_mean = bool(self.config.get("crypto.content_key_use_batch_mean", True))
            use_ema = bool(self.config.get("crypto.content_key_ema", True))
            ema_m = float(self.config.get("crypto.content_key_momentum", 0.92))
            ema_m = min(max(ema_m, 0.0), 0.999)
            use_b_flip_aug = bool(self.config.get("crypto.content_key_b_flip_aug", True))
            use_teacher_mv = bool(self.config.get("crypto.content_key_use_teacher_mv", True))
            teacher_mv_k = int(self.config.get("crypto.content_key_teacher_mv_k", 8))
            teacher_mv_k = max(0, teacher_mv_k)

            if not hasattr(self, "fixed_A_emb"):
                self.fixed_A_emb = None
            if not hasattr(self, "fixed_B_emb"):
                self.fixed_B_emb = None


            mask_A = self._focus_crypto_mask(self.mask.get("head", None))
            emb_A = ref_emb(self.img, mask_A)
            if emb_A is None:
                return None
            emb_A = emb_A.mean(dim=0, keepdim=True) if use_batch_mean else emb_A[:1]
            emb_A = torch.nn.functional.normalize(emb_A, dim=-1)
            if self.fixed_A_emb is None:
                self.fixed_A_emb = emb_A.detach()
            elif use_ema:
                self.fixed_A_emb = torch.nn.functional.normalize(
                    ema_m * self.fixed_A_emb + (1.0 - ema_m) * emb_A.detach(), dim=-1
                )
            else:
                self.fixed_A_emb = emb_A.detach()

            if self.fixed_B_emb is None:
                emb_B_list = []


                mid_B_for_id = self.mid_B_face_img if (
                    bool(self.config.get("crypto.teacher_face_only", False)) and self.mid_B_face_img is not None
                ) else self.mid_B_img
                mid_B_mask = self.mid_B_face_mask if (
                    bool(self.config.get("crypto.teacher_face_only", False)) and self.mid_B_face_mask is not None
                ) else None
                emb_B0 = ref_emb(mid_B_for_id, mid_B_mask)
                if emb_B0 is not None:
                    emb_B_list.append(emb_B0)
                if use_b_flip_aug:
                    try:
                        mid_b_flip = torch.flip(mid_B_for_id, dims=[2])
                        mid_b_mask_flip = torch.flip(mid_B_mask, dims=[2]) if mid_B_mask is not None else None
                        emb_B_flip = ref_emb(mid_b_flip, mid_b_mask_flip)
                        if emb_B_flip is not None:
                            emb_B_list.append(emb_B_flip)
                    except Exception:
                        pass


                if use_teacher_mv and teacher_mv_k > 0 and len(getattr(self, "teacher_map", {})) > 0:
                    try:
                        import cv2
                        frame_paths = sorted(set(self.teacher_map.values()))
                        if len(frame_paths) > 0:
                            k = min(teacher_mv_k, len(frame_paths))
                            idxs = np.linspace(0, len(frame_paths) - 1, num=k, dtype=int)
                            H, W = self.img.shape[1], self.img.shape[2]
                            for ii in idxs.tolist():
                                p = frame_paths[ii]
                                img = cv2.imread(p)
                                if img is None:
                                    continue
                                img = cv2.resize(img, (W, H)).astype(np.float32) / 255.0
                                img_t = torch.from_numpy(img).unsqueeze(0).float().cuda()
                                mask_t = None
                                if bool(self.config.get("crypto.teacher_face_only", False)):
                                    img_t, mask_t = self._build_face_only_teacher_ref(
                                        img_t, source_img=None, bg_mode="white"
                                    )
                                emb_t = ref_emb(img_t, mask_t)
                                if emb_t is not None:
                                    emb_B_list.append(emb_t)
                    except Exception:
                        pass

                if len(emb_B_list) == 0:
                    return None
                emb_B = torch.cat(emb_B_list, dim=0)
                emb_B = emb_B.mean(dim=0, keepdim=True) if use_batch_mean else emb_B[:1]
                self.fixed_B_emb = torch.nn.functional.normalize(emb_B, dim=-1).detach()

            emb_A = self.fixed_A_emb
            emb_B = self.fixed_B_emb
            alpha = float(self.config.get("crypto.mid_alpha", 0.5))
            emb_mid = torch.nn.functional.normalize((1.0 - alpha) * emb_A + alpha * emb_B, dim=-1)
            if emb_mid.shape[0] != batch_size:
                if emb_mid.shape[0] == 1:
                    emb_mid = emb_mid.expand(batch_size, -1)
                elif batch_size == 1:
                    emb_mid = emb_mid[:1]
                else:
                    reps = (batch_size // emb_mid.shape[0]) + 1
                    emb_mid = emb_mid.repeat(reps, 1)[:batch_size]

            return self.keynet(emb_mid)

        def _get_target_identity_code(self, batch_size, mode=None, key=None):
            """Return the condition vector used by target-aware crypto/carriers.

            The AB path returns a stable B/teacher identity code when target-aware
            coupling or identity carriers are enabled.
            """
            has_carrier_condition = (
                bool(self.config.get("crypto.explicit_identity_carrier_enable", False))
                or bool(self.config.get("crypto.region_identity_adapter_enable", False))
                or bool(self.config.get("crypto.geometry_identity_carrier_enable", False))
            )
            if not bool(self.config.get("crypto.target_aware_coupling", False)) and not has_carrier_condition:
                return None
            requested_mode = str(mode or self.config.get("crypto.target_aware_code_mode", "target")).lower()
            if requested_mode in {"none", "off", "disable", "disabled"}:
                return None
            if self.arcface is None or self.mid_B_img is None:
                return None

            if not hasattr(self, "fixed_A_emb"):
                self.fixed_A_emb = None
            if not hasattr(self, "fixed_B_emb"):
                self.fixed_B_emb = None
            if self.fixed_B_emb is None:


                _ = self._get_content_key(batch_size)
            if self.fixed_B_emb is None:
                return None

            mode = requested_mode
            emb_B = self.fixed_B_emb
            code_is_packed = False
            if mode == "mid" and self.fixed_A_emb is not None:
                alpha = float(self.config.get("crypto.mid_alpha", 0.5))
                code = F.normalize((1.0 - alpha) * self.fixed_A_emb + alpha * emb_B, dim=-1)
            elif mode == "delta" and self.fixed_A_emb is not None:
                code = F.normalize(emb_B - self.fixed_A_emb, dim=-1)
            elif mode in {"source_target_delta", "target_delta_source", "direction_pack", "a2b"} and self.fixed_A_emb is not None:
                emb_A = F.normalize(self.fixed_A_emb, dim=-1)
                emb_B_norm = F.normalize(emb_B, dim=-1)
                delta = F.normalize(emb_B_norm - emb_A, dim=-1)
                code = torch.cat([emb_A, emb_B_norm, delta], dim=-1)
                code_is_packed = True
            else:
                code = emb_B

            if code.shape[0] != batch_size:
                if code.shape[0] == 1:
                    code = code.expand(batch_size, -1)
                elif batch_size == 1:
                    code = code[:1]
                else:
                    reps = (batch_size // code.shape[0]) + 1
                    code = code.repeat(reps, 1)[:batch_size]
            if not code_is_packed:
                code = F.normalize(code, dim=-1)
            if bool(self.config.get("crypto.target_code_detach", True)):
                code = code.detach()
            return code

        def _target_shape_for_batch(self, batch_size, device, dtype):
            shape = getattr(self, "target_flame_shape", None)
            if shape is None:
                return None
            shape = shape.to(device=device, dtype=dtype)
            if shape.dim() == 1:
                shape = shape.unsqueeze(0)
            if shape.shape[0] == batch_size:
                return shape
            if shape.shape[0] == 1:
                return shape.expand(batch_size, -1)
            reps = (batch_size // shape.shape[0]) + 1
            return shape.repeat(reps, 1)[:batch_size]

        def _merge_body_part_indices(self, body_parts, keys, device):
            merged = []
            for key in keys:
                if key in body_parts:
                    idx = body_parts[key]
                    if isinstance(idx, torch.Tensor):
                        idx = idx.detach().cpu().long()
                    else:
                        idx = torch.as_tensor(idx, dtype=torch.long)
                    if idx.numel() > 0:
                        merged.append(idx)
            if not merged:
                return None
            idx = torch.unique(torch.cat(merged, dim=0)).to(device=device, dtype=torch.long)
            return idx if idx.numel() > 0 else None

        def _feature_structure_vector(self, verts):
            """Extract differentiable inner-feature proportions from FLAME vertices.

            The vector intentionally uses only broad vertex groups.  It supervises
            nose/mouth/eye-region proportions without requiring an external 2D
            landmark detector, and the separate outline vector keeps face width and
            height from becoming the main identity-change route.
            """
            if verts is None or verts.dim() != 3:
                return None, None
            try:
                body_parts = self.facewrapper.flame_dec.get_body_parts()
            except Exception:
                return None, None

            device = verts.device
            face_idx = self._merge_body_part_indices(
                body_parts,
                ("face", "forehead", "nose", "mouth", "mouthnlips", "lips"),
                device,
            )
            nose_idx = self._merge_body_part_indices(body_parts, ("nose",), device)
            mouth_idx = self._merge_body_part_indices(body_parts, ("mouth", "mouthnlips", "lips"), device)
            left_eye_idx = self._merge_body_part_indices(
                body_parts,
                ("left_eye_region", "left_inner_eye_region", "left_eye_lid"),
                device,
            )
            right_eye_idx = self._merge_body_part_indices(
                body_parts,
                ("right_eye_region", "right_inner_eye_region", "right_eye_lid"),
                device,
            )
            if face_idx is None or nose_idx is None or mouth_idx is None:
                return None, None

            eps = 1.0e-6

            def _stats(idx):
                pts = verts[:, idx, :]
                x = pts[..., 0]
                y = pts[..., 1]
                xmin = x.amin(dim=1)
                xmax = x.amax(dim=1)
                ymin = y.amin(dim=1)
                ymax = y.amax(dim=1)
                return {
                    "w": (xmax - xmin).clamp_min(eps),
                    "h": (ymax - ymin).abs().clamp_min(eps),
                    "cx": x.mean(dim=1),
                    "cy": y.mean(dim=1),
                    "ymin": ymin,
                    "ymax": ymax,
                }

            face = _stats(face_idx)
            nose = _stats(nose_idx)
            mouth = _stats(mouth_idx)
            face_w = face["w"].clamp_min(eps)
            face_h = face["h"].clamp_min(eps)

            features = [
                nose["w"] / face_w,
                nose["h"] / face_h,
                mouth["w"] / face_w,
                mouth["h"] / face_h,
                (nose["cy"] - mouth["cy"]).abs() / face_h,
                torch.minimum((mouth["cy"] - face["ymin"]).abs(), (mouth["cy"] - face["ymax"]).abs()) / face_h,
            ]

            if left_eye_idx is not None and right_eye_idx is not None:
                left_eye = _stats(left_eye_idx)
                right_eye = _stats(right_eye_idx)
                features.extend(
                    [
                        (left_eye["cx"] - right_eye["cx"]).abs() / face_w,
                        0.5 * (left_eye["h"] + right_eye["h"]) / face_h,
                    ]
                )

            feat = torch.stack(features, dim=-1)
            outline = torch.stack([face_w, face_h], dim=-1)
            return feat, outline

        def _flame_delta_structure_vector(self, verts):
            """Low-dimensional FLAME identity geometry used only by opt-in W deltas."""
            if verts is None or verts.dim() != 3:
                return None
            try:
                body_parts = self.facewrapper.flame_dec.get_body_parts()
            except Exception:
                return None

            device = verts.device
            face_idx = self._merge_body_part_indices(
                body_parts,
                ("face", "forehead", "nose", "mouth", "mouthnlips", "lips"),
                device,
            )
            nose_idx = self._merge_body_part_indices(body_parts, ("nose",), device)
            mouth_idx = self._merge_body_part_indices(body_parts, ("mouth", "mouthnlips", "lips"), device)
            left_eye_idx = self._merge_body_part_indices(
                body_parts,
                ("left_eye_region", "left_inner_eye_region", "left_eye_lid"),
                device,
            )
            right_eye_idx = self._merge_body_part_indices(
                body_parts,
                ("right_eye_region", "right_inner_eye_region", "right_eye_lid"),
                device,
            )
            if face_idx is None or nose_idx is None or mouth_idx is None:
                return None

            eps = 1.0e-6

            def _stats(idx):
                pts = verts[:, idx, :]
                x = pts[..., 0]
                y = pts[..., 1]
                z = pts[..., 2]
                xmin = x.amin(dim=1)
                xmax = x.amax(dim=1)
                ymin = y.amin(dim=1)
                ymax = y.amax(dim=1)
                return {
                    "w": (xmax - xmin).clamp_min(eps),
                    "h": (ymax - ymin).abs().clamp_min(eps),
                    "cx": x.mean(dim=1),
                    "cy": y.mean(dim=1),
                    "cz": z.mean(dim=1),
                    "zstd": z.std(dim=1, unbiased=False).clamp_min(eps),
                    "ymin": ymin,
                    "ymax": ymax,
                }

            face = _stats(face_idx)
            nose = _stats(nose_idx)
            mouth = _stats(mouth_idx)
            face_w = face["w"].clamp_min(eps)
            face_h = face["h"].clamp_min(eps)

            face_pts = verts[:, face_idx, :]
            x = face_pts[..., 0]
            y = face_pts[..., 1]
            lower_sigma = (0.22 * face_h).unsqueeze(1).clamp_min(eps)
            lower_w = torch.exp(-((y - mouth["cy"].unsqueeze(1)) / lower_sigma) ** 2)
            lower_den = lower_w.sum(dim=1).clamp_min(eps)
            lower_cx = (x * lower_w).sum(dim=1) / lower_den
            lower_var = (((x - lower_cx.unsqueeze(1)) ** 2) * lower_w).sum(dim=1) / lower_den
            lower_width = (2.0 * torch.sqrt(lower_var.clamp_min(eps))) / face_w

            features = [
                nose["w"] / face_w,
                nose["h"] / face_h,
                (nose["cz"] - face["cz"]) / face["zstd"].clamp_min(eps),
                mouth["w"] / face_w,
                mouth["h"] / face_h,
                (nose["cy"] - mouth["cy"]).abs() / face_h,
                torch.minimum((mouth["cy"] - face["ymin"]).abs(), (mouth["cy"] - face["ymax"]).abs()) / face_h,
                lower_width,
            ]

            if left_eye_idx is not None and right_eye_idx is not None:
                left_eye = _stats(left_eye_idx)
                right_eye = _stats(right_eye_idx)
                features.extend(
                    [
                        (left_eye["cx"] - right_eye["cx"]).abs() / face_w,
                        0.5 * (left_eye["h"] + right_eye["h"]) / face_h,
                    ]
                )

            return torch.stack(features, dim=-1)

        def _target_structure_vertices(self, batch_size, device, dtype):
            target_shape = self._target_shape_for_batch(batch_size, device, dtype)
            if target_shape is None:
                return None
            flame_params = {}
            for key, val in self.flame_params.items():
                if key == "shape":
                    flame_params[key] = target_shape
                else:
                    flame_params[key] = val.detach()
            with torch.no_grad():
                verts, _, _ = self.facewrapper.flame_forward(flame_params)
            return verts.detach()
