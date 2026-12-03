import numpy as np
import torch
import torch.nn.functional as F

from keyavatar_core.kornia_ops import gaussian_blur2d
from utils import ssim


class CryptoLossMixin:
        def compute_crypto_losses(self, outputs):
            """Phase 13: Crypto specific losses"""
            loss_dict = {k: torch.tensor(0.0).cuda() for k in [
                "loss_pho/rgb.obj", "loss_pho/rgb.hair", "loss_pho/rgb.head", "loss_pho/rgb.basic_head",
                "loss_geo/silh.hair", "loss_geo/depth.head", "loss_geo/normal.head",
                "loss_pho/ssim.obj", "loss_pho/ssim.hair", "loss_pho/ssim.head",
                "loss_reg/mesh.laplacian", "loss_reg/mesh.normal", "loss_reg/mesh.edges", "loss_reg/mesh.vscale",
                "loss_reg/silh.solid_hair"
            ]}


            enc_out = outputs['enc']
            dec_out = outputs['dec']
            wrong_out = outputs.get('wrong', None)
            key = outputs['key']
            key_wrong = outputs.get("key_wrong", None)


            def _mix_face_fuse(face_img, fuse_img, alpha_key, default_alpha):
                alpha = float(self.config.get(alpha_key, default_alpha))
                alpha = min(max(alpha, 0.0), 1.0)
                if face_img is None:
                    return fuse_img
                if fuse_img is None:
                    return face_img
                if alpha <= 0.0:
                    return face_img
                if alpha >= 1.0:
                    return fuse_img
                return (1.0 - alpha) * face_img + alpha * fuse_img

            def _merge_masks(ma, mb):
                if ma is None:
                    return mb
                if mb is None:
                    return ma
                return torch.clamp(ma.float() + mb.float(), min=0.0, max=1.0)

            def _mix_masks(ma, mb, wa=1.0, wb=1.0):
                if ma is None and mb is None:
                    return None
                if ma is None:
                    return torch.clamp(float(wb) * mb.float(), min=0.0, max=1.0)
                if mb is None:
                    return torch.clamp(float(wa) * ma.float(), min=0.0, max=1.0)
                return torch.clamp(float(wa) * ma.float() + float(wb) * mb.float(), min=0.0, max=1.0)

            img_C_face = enc_out.get('render_face', enc_out['render_fuse'])
            img_A_hat_face = dec_out.get('render_face', dec_out['render_fuse'])
            img_C_face_id = enc_out.get("render_face_id", None)
            img_C_face_nat = enc_out.get("render_face_nat", None)
            img_C_fuse = enc_out.get("render_fuse", img_C_face)
            img_A_hat_fuse = dec_out.get("render_fuse", img_A_hat_face)
            img_C_mixed = _mix_face_fuse(img_C_face, img_C_fuse, "crypto.enc_fused_loss_alpha", 0.35)
            img_A_hat_mixed = _mix_face_fuse(img_A_hat_face, img_A_hat_fuse, "crypto.dec_fused_loss_alpha", 0.20)


            img_C_fuse_raw = enc_out.get("render_fuse_raw", img_C_fuse)


            use_structured_loss_routing = False
            use_b_minimal_route = False
            b2_enable = False
            b3_enable = False
            b4_enable = False
            s3_strong_enable = False
            wrong_to_c_enable = False
            path_split_enable = False
            b6_two_stage_enable = False
            img_A = self.img
            img_wrong = None
            img_wrong_nat = None
            if wrong_out is not None:
                img_wrong_face = wrong_out.get('render_face', wrong_out['render_fuse'])
                img_wrong_face_id = wrong_out.get("render_face_id", None)
                img_wrong_face_nat = wrong_out.get("render_face_nat", None)
                img_wrong_fuse = wrong_out.get("render_fuse", img_wrong_face)
                img_wrong_mixed = _mix_face_fuse(
                    img_wrong_face,
                    img_wrong_fuse,
                    "crypto.wrong_fused_loss_alpha",
                    0.25,
                )
                if use_structured_loss_routing:
                    img_wrong = img_wrong_face_id if img_wrong_face_id is not None else img_wrong_face
                    img_wrong_nat = img_wrong_face_nat if img_wrong_face_nat is not None else img_wrong_fuse
                else:
                    img_wrong = img_wrong_mixed
                    img_wrong_nat = img_wrong_mixed


            b2_c_final_fuse_alpha = float(self.config.get("crypto.b2_c_final_fuse_alpha", 0.65))
            b2_c_final_fuse_alpha = min(max(b2_c_final_fuse_alpha, 0.0), 1.0)
            b2_nat_face_scale = float(self.config.get("crypto.b2_nat_face_scale", 0.28))
            b2_nat_transition_scale = float(self.config.get("crypto.b2_nat_transition_scale", 1.0))
            b2_nat_nonface_scale = float(self.config.get("crypto.b2_nat_nonface_scale", 1.0))
            b2_nat_face_scale = min(max(b2_nat_face_scale, 0.0), 1.0)
            b2_nat_transition_scale = min(max(b2_nat_transition_scale, 0.0), 2.0)
            b2_nat_nonface_scale = min(max(b2_nat_nonface_scale, 0.0), 2.0)
            b2_fused_coupling_scale = float(self.config.get("crypto.b2_fused_coupling_scale", 0.55))
            b2_fused_coupling_scale = min(max(b2_fused_coupling_scale, 0.0), 1.0)
            b2_dark_shift_scale = float(self.config.get("crypto.b2_dark_shift_scale", 0.55))
            b2_dark_shift_scale = max(b2_dark_shift_scale, 0.0)
            b2_dark_seam_scale = float(self.config.get("crypto.b2_dark_seam_scale", 0.85))
            b2_dark_seam_scale = max(b2_dark_seam_scale, 0.0)
            b2_dark_margin = float(self.config.get("crypto.b2_dark_margin", 0.045))
            b2_dark_margin = min(max(b2_dark_margin, 0.0), 0.20)
            s1_enable = bool(self.config.get("crypto.s1_enable", False))
            b3_dec_supervise_fuse_alpha = float(self.config.get("crypto.b3_dec_supervise_fuse_alpha", 0.12))
            b3_dec_supervise_fuse_alpha = min(max(b3_dec_supervise_fuse_alpha, 0.0), 1.0)
            b3_dec_core_boost = float(self.config.get("crypto.b3_dec_core_boost", 1.35))
            b3_dec_core_boost = min(max(b3_dec_core_boost, 1.0), 3.0)
            b3_dec_boundary_boost = float(self.config.get("crypto.b3_dec_boundary_boost", 1.45))
            b3_dec_boundary_boost = min(max(b3_dec_boundary_boost, 1.0), 3.0)
            b3_dec_global_scale = float(self.config.get("crypto.b3_dec_global_scale", 0.75))
            b3_dec_global_scale = min(max(b3_dec_global_scale, 0.1), 1.0)
            p1_p2_combined = bool(self.config.get("crypto.p1_p2_combined", False))
            p1_p2_refine_enable = bool(self.config.get("crypto.p1_p2_refine_enable", p1_p2_combined))


            b4_c_final_nat_alpha = float(self.config.get("crypto.b4_c_final_nat_alpha", 0.20))
            b4_c_final_nat_alpha = min(max(b4_c_final_nat_alpha, 0.0), 1.0)
            b4_c_final_detach_id = bool(self.config.get("crypto.b4_c_final_detach_id", False))
            b4_c_final_detach_nat = bool(self.config.get("crypto.b4_c_final_detach_nat", False))
            b4_use_id_for_c_guards = bool(self.config.get("crypto.b4_use_id_for_c_guards", True))
            b4_guard_coupling_scale = float(self.config.get("crypto.b4_guard_coupling_scale", 0.70))
            b4_guard_coupling_scale = min(max(b4_guard_coupling_scale, 0.0), 1.0)
            b4_strong_enable = bool(self.config.get("crypto.b4_strong_enable", False))
            b4_strong_ring_only = bool(self.config.get("crypto.b4_strong_ring_only", True))
            b4_strong_ring_hard = bool(self.config.get("crypto.b4_strong_ring_hard", True))
            b4_strong_ring_thr = float(self.config.get("crypto.b4_strong_ring_thr", 0.035))
            b4_strong_ring_thr = min(max(b4_strong_ring_thr, 0.0), 1.0)
            b4_strong_ring_nat_alpha = float(self.config.get("crypto.b4_strong_ring_nat_alpha", -1.0))
            b4_strong_ring_nat_alpha = min(max(b4_strong_ring_nat_alpha, -1.0), 1.0)


            b4_mid_enable = bool(self.config.get("crypto.b4_mid_enable", False))
            b4_mid_nat_alpha_min = float(self.config.get("crypto.b4_mid_nat_alpha_min", 0.10))
            b4_mid_nat_alpha_max = float(self.config.get("crypto.b4_mid_nat_alpha_max", 0.32))
            b4_mid_nat_alpha_start_step = int(self.config.get("crypto.b4_mid_nat_alpha_start_step", 900))
            b4_mid_nat_alpha_ramp_steps = int(self.config.get("crypto.b4_mid_nat_alpha_ramp_steps", 1200))
            b4_mid_nat_alpha_min = min(max(b4_mid_nat_alpha_min, 0.0), 1.0)
            b4_mid_nat_alpha_max = min(max(b4_mid_nat_alpha_max, 0.0), 1.0)
            if b4_mid_nat_alpha_max < b4_mid_nat_alpha_min:
                b4_mid_nat_alpha_max = b4_mid_nat_alpha_min
            b4_mid_nat_alpha_start_step = max(b4_mid_nat_alpha_start_step, 0)
            b4_mid_nat_alpha_ramp_steps = max(b4_mid_nat_alpha_ramp_steps, 0)

            b4_nat_alpha_phase = 0.0
            b4_c_final_nat_alpha_eff = b4_c_final_nat_alpha
            if b4_enable and b4_mid_enable:
                if self.global_step < b4_mid_nat_alpha_start_step:
                    b4_nat_alpha_phase = 0.0
                elif b4_mid_nat_alpha_ramp_steps <= 0:
                    b4_nat_alpha_phase = 1.0
                else:
                    b4_nat_alpha_phase = float(self.global_step - b4_mid_nat_alpha_start_step) / float(
                        b4_mid_nat_alpha_ramp_steps
                    )
                    b4_nat_alpha_phase = min(max(b4_nat_alpha_phase, 0.0), 1.0)
                b4_c_final_nat_alpha_eff = b4_mid_nat_alpha_min + (
                    b4_mid_nat_alpha_max - b4_mid_nat_alpha_min
                ) * b4_nat_alpha_phase
                b4_c_final_nat_alpha_eff = min(max(b4_c_final_nat_alpha_eff, 0.0), 1.0)
            elif b4_enable:
                b4_nat_alpha_phase = 1.0
            b4_strong_ring_nat_alpha_eff = b4_c_final_nat_alpha_eff
            if b4_strong_ring_nat_alpha >= 0.0:
                b4_strong_ring_nat_alpha_eff = b4_strong_ring_nat_alpha
            s4_enable = bool(self.config.get("crypto.s4_enable", False))
            if use_structured_loss_routing:
                img_C_id = img_C_face_id if img_C_face_id is not None else img_C_face
                img_C_nat = img_C_face_nat if img_C_face_nat is not None else img_C_fuse
                if b4_enable:
                    c_id_for_final = img_C_id.detach() if b4_c_final_detach_id else img_C_id
                    c_nat_for_final = img_C_nat.detach() if b4_c_final_detach_nat else img_C_nat
                    img_C_final = (1.0 - b4_c_final_nat_alpha_eff) * c_id_for_final + b4_c_final_nat_alpha_eff * c_nat_for_final
                elif b2_enable and b2_c_final_fuse_alpha < 1.0:
                    img_C_final = _mix_face_fuse(
                        img_C_id,
                        img_C_fuse,
                        "crypto.b2_c_final_fuse_alpha",
                        b2_c_final_fuse_alpha,
                    )
                else:
                    img_C_final = img_C_fuse


                if p1_p2_refine_enable:
                    refine_alpha = float(self.config.get("crypto.p1_p2_dec_refine_alpha", 0.10))
                    refine_alpha = min(max(refine_alpha, 0.0), 0.35)
                    img_A_hat = _mix_face_fuse(
                        img_A_hat_face,
                        img_A_hat_fuse,
                        "crypto.p1_p2_dec_refine_alpha",
                        refine_alpha,
                    )
                elif b3_enable and b3_dec_supervise_fuse_alpha < 1.0:
                    img_A_hat = _mix_face_fuse(
                        img_A_hat_face,
                        img_A_hat_fuse,
                        "crypto.b3_dec_supervise_fuse_alpha",
                        b3_dec_supervise_fuse_alpha,
                    )
                else:
                    img_A_hat = img_A_hat_fuse
                img_A_hat_core = img_A_hat_face
            else:
                img_C_id = img_C_mixed
                img_C_nat = img_C_mixed
                img_C_final = img_C_mixed
                img_A_hat = img_A_hat_mixed
                img_A_hat_core = img_A_hat_mixed


            img_C = img_C_id


            img_C_id_path = img_C_id
            img_C_nat_path = img_C_nat if img_C_nat is not None else img_C_final
            img_C_guard = img_C_id if (b4_enable and b4_use_id_for_c_guards) else img_C_final
            strict_route_split = bool(self.config.get("crypto.strict_loss_route_split", False))


            img_C_natural_route = img_C_nat_path if strict_route_split else img_C_final
            img_C_artifact_route = img_C_natural_route
            img_C_range_route = img_C_nat_path if strict_route_split else img_C_fuse
            img_C_seam_route = (
                img_C_nat_path
                if (strict_route_split and bool(self.config.get("crypto.route_split_seam_on_nat", True)))
                else img_C_fuse
            )
            metric_b4_ring_coverage = torch.tensor(0.0, device=img_C_id.device)


            mask_head_A_raw = self.mask.get("head", None)
            mask_head_A = self._focus_crypto_mask(mask_head_A_raw)

            mask_head_enc_raw = enc_out.get("raster_headmask", None)
            if mask_head_enc_raw is None:
                mask_head_enc_raw = self.mask.get("head", None)
            mask_head_enc = self._focus_crypto_mask(mask_head_enc_raw)

            mask_head_dec_raw = dec_out.get("raster_headmask", None)
            if mask_head_dec_raw is None:
                mask_head_dec_raw = self.mask.get("head", None)
            use_dec_focus_mask = bool(self.config.get("crypto.dec_use_focus_mask", False))
            mask_head_dec = self._focus_crypto_mask(mask_head_dec_raw) if use_dec_focus_mask else mask_head_dec_raw

            exclude_hair_loss = self.stage == "crypto" and bool(self.config.get("crypto.exclude_hair_from_crypto_loss", True))
            full_fg_global = self.mask.get("full", None)
            if exclude_hair_loss and self.mask.get("head", None) is not None:
                full_fg_global = self.mask.get("head", None)
            enc_full_fg = enc_out.get("fullmask", None)
            if exclude_hair_loss:
                enc_full_fg = full_fg_global
            elif enc_full_fg is None:
                enc_full_fg = full_fg_global
            dec_full_fg = dec_out.get("fullmask", None)
            if exclude_hair_loss:
                dec_full_fg = full_fg_global
            elif dec_full_fg is None:
                dec_full_fg = full_fg_global

            region_A = self._build_crypto_regions(mask_head_A, full_fg_global, branch="enc")
            region_enc = self._build_crypto_regions(mask_head_enc, enc_full_fg, branch="enc")
            region_dec = self._build_crypto_regions(mask_head_dec, dec_full_fg, branch="dec")
            if use_structured_loss_routing and b4_enable and b4_strong_enable:
                ring_mask = region_enc.get("transition", None)
                if ring_mask is None and b4_strong_ring_only:
                    ring_mask = self._boundary_ring(region_enc.get("core", None), int(self.config.get("crypto.boundary_k", 5)))
                if ring_mask is not None:
                    ring_mask = torch.clamp(ring_mask.float(), min=0.0, max=1.0)
                    if b4_strong_ring_hard:
                        ring_mask = (ring_mask > b4_strong_ring_thr).float()
                    ring3 = ring_mask.unsqueeze(-1).expand(-1, -1, -1, 3)
                    c_id_for_final = img_C_id.detach() if b4_c_final_detach_id else img_C_id
                    c_nat_for_final = img_C_nat.detach() if b4_c_final_detach_nat else img_C_nat
                    core_nat_alpha = float(self.config.get("crypto.b4_strong_core_nat_alpha", 0.0))
                    core_nat_alpha = min(max(core_nat_alpha, 0.0), 0.45)
                    base_mix = (
                        (1.0 - core_nat_alpha) * c_id_for_final
                        + core_nat_alpha * c_nat_for_final
                    )
                    ring_mix = (
                        (1.0 - b4_strong_ring_nat_alpha_eff) * c_id_for_final
                        + b4_strong_ring_nat_alpha_eff * c_nat_for_final
                    )
                    if b4_strong_ring_only:
                        img_C_final = base_mix * (1.0 - ring3) + ring_mix * ring3
                    else:
                        img_C_final = ring_mix
                    metric_b4_ring_coverage = ring_mask.mean().detach()
                else:
                    img_C_final = img_C_id.detach() if b4_c_final_detach_id else img_C_id
                    metric_b4_ring_coverage = torch.tensor(0.0, device=img_C_id.device)
                img_C_guard = img_C_id if b4_use_id_for_c_guards else img_C_final
            region_wrong = None
            mask_wrong_supervise = None
            if wrong_out is not None:
                mask_head_wrong_raw = wrong_out.get("raster_headmask", None)
                if mask_head_wrong_raw is None:
                    mask_head_wrong_raw = self.mask.get("head", None)
                wrong_full_fg = wrong_out.get("fullmask", None)
                if exclude_hair_loss:
                    wrong_full_fg = full_fg_global
                elif wrong_full_fg is None:
                    wrong_full_fg = full_fg_global
                region_wrong = self._build_crypto_regions(mask_head_wrong_raw, wrong_full_fg, branch="wrong")
                use_wrong_focus = bool(self.config.get("crypto.wrong_use_focus_mask", True))
                mask_wrong_supervise = region_wrong["core"] if use_wrong_focus else region_wrong["raw"]
                if bool(self.config.get("crypto.wrong_use_transition_mask", False)):
                    mask_wrong_supervise = _merge_masks(mask_wrong_supervise, region_wrong["transition"])

            mask_A_id = region_A["core"]
            mask_C_id = region_enc["core"]
            mask_Ahat_id = region_dec["core"]


            if use_b_minimal_route:
                mask_target_supervise = region_enc["core"]
            else:
                mask_target_supervise = region_enc["core"]
                if bool(self.config.get("crypto.target_use_transition_mask", True)):
                    mask_target_supervise = _merge_masks(mask_target_supervise, region_enc["transition"])

            mask_dec_supervise = region_dec["core"]
            if bool(self.config.get("crypto.dec_use_transition_mask", True)):
                mask_dec_supervise = _merge_masks(mask_dec_supervise, region_dec["transition"])


            mask_natural_reg = region_enc["core"]
            if bool(self.config.get("crypto.use_transition_for_natural", True)):
                if use_b_minimal_route and bool(self.config.get("crypto.b_minimal_natural_transition_only", False)):
                    mask_natural_reg = region_enc["transition"]
                else:
                    mask_natural_reg = _merge_masks(mask_natural_reg, region_enc["transition"])


            if b2_enable:
                mask_natural_reg = None
                if b2_nat_face_scale > 0.0:
                    mask_natural_reg = _mix_masks(mask_natural_reg, region_enc.get("core", None), 1.0, b2_nat_face_scale)
                if b2_nat_transition_scale > 0.0:
                    mask_natural_reg = _mix_masks(
                        mask_natural_reg,
                        region_enc.get("transition", None),
                        1.0,
                        b2_nat_transition_scale,
                    )
                if b2_nat_nonface_scale > 0.0:
                    mask_natural_reg = _mix_masks(
                        mask_natural_reg,
                        region_enc.get("nonface", None),
                        1.0,
                        b2_nat_nonface_scale,
                    )

            eye_focus_mask = None
            if bool(self.config.get("crypto.enable_eye_compensation", False)):
                eye_mask_base = region_enc.get("core", None)
                if eye_mask_base is None:
                    eye_mask_base = mask_head_enc
                eye_focus_mask = self._build_eye_focus_mask(eye_mask_base)
            oral_focus_mask = None
            if s4_enable and bool(self.config.get("crypto.enable_oral_compensation", False)):
                oral_mask_base = region_enc.get("core", None)
                if oral_mask_base is None:
                    oral_mask_base = mask_head_enc
                oral_focus_mask = self._build_oral_focus_mask(oral_mask_base)


            self.buffer['gt_head'] = img_A


            face_mask_cycle = mask_dec_supervise

            if face_mask_cycle is not None:
                face_mask_cycle = face_mask_cycle.unsqueeze(-1).expand(-1, -1, -1, 3)
                loss_cycle_img = torch.nn.functional.l1_loss(img_A_hat * face_mask_cycle, img_A * face_mask_cycle)
            else:
                loss_cycle_img = torch.nn.functional.l1_loss(img_A_hat, img_A)


            loss_away = torch.tensor(0.0).cuda()
            loss_target_id = torch.tensor(0.0).cuda()
            loss_target_pixel = torch.tensor(0.0).cuda()
            loss_cycle_id = torch.tensor(0.0).cuda()
            loss_wrong_key = torch.tensor(0.0).cuda()
            loss_wrong_feature_sep = torch.tensor(0.0).cuda()
            metric_wrong_feature_l1 = torch.tensor(0.0).cuda()
            loss_lpips = torch.tensor(0.0).cuda()
            sim_A_C = torch.tensor(0.0).cuda()
            sim_A_Ahat = torch.tensor(0.0).cuda()
            sim_A_Ahat_raw = torch.tensor(0.0).cuda()
            sim_A_Ahat_samecrop = torch.tensor(0.0).cuda()
            sim_A_Ahat_nomask = torch.tensor(0.0).cuda()
            sim_A_Ahat_crop_gap = torch.tensor(0.0).cuda()
            sim_A_wrong = torch.tensor(0.0).cuda()
            sim_C_target = torch.tensor(0.0).cuda()
            sim_A_B = torch.tensor(0.0).cuda()
            sim_A_target = torch.tensor(0.0).cuda()

            target_idx = outputs.get("target_idx", -1)

            teacher_img_raw = self.buffer.get("teacher_img", None)
            teacher_face_img = self.buffer.get("teacher_face_img", None)
            teacher_face_mask = self.buffer.get("teacher_face_mask", None)
            teacher_img = (
                teacher_face_img
                if bool(self.config.get("crypto.teacher_face_only", False)) and teacher_face_img is not None
                else teacher_img_raw
            )
            teacher_use_pixel = self.config.get("crypto.teacher_use_pixel", True)
            teacher_use_id = self.config.get("crypto.teacher_use_id", True)


            disable_teacher_color_terms = bool(self.config.get("crypto.disable_teacher_color_terms", True))
            luma_only_target_pixel = bool(
                self.config.get("crypto.target_pixel_luma_only_when_no_teacher_color", True)
            )
            away_from_source = self.config.get("crypto.away_from_source", True)
            teacher_lowpass = self.config.get("crypto.teacher_lowpass", False)
            teacher_lowpass_k = int(self.config.get("crypto.teacher_lowpass_k", 1))
            lpips_lowpass = self.config.get("crypto.lpips_lowpass", False)
            lpips_lowpass_k = int(self.config.get("crypto.lpips_lowpass_k", 1))
            teacher_natural_alpha = float(self.config.get("crypto.teacher_natural_alpha", 0.65))
            teacher_natural_alpha = min(max(teacher_natural_alpha, 0.0), 1.0)
            teacher_boundary_alpha = float(self.config.get("crypto.teacher_boundary_alpha", 0.80))
            teacher_boundary_alpha = min(max(teacher_boundary_alpha, 0.0), 1.0)
            teacher_transition_alpha = float(self.config.get("crypto.teacher_transition_alpha", 0.75))
            teacher_transition_alpha = min(max(teacher_transition_alpha, 0.0), 1.0)
            mask_erosion_k = int(self.config.get("crypto.mask_erosion", 0))


            max_erode_global = int(self.config.get("crypto.max_mask_erosion", 3))
            if max_erode_global > 0:
                mask_erosion_k = min(mask_erosion_k, max_erode_global)

            if self.config.get("pipe.use_hair", False):
                max_erode_hair = int(self.config.get("crypto.max_mask_erosion_when_hair", 3))
                mask_erosion_k = min(mask_erosion_k, max_erode_hair)
            teacher_mask = mask_target_supervise
            teacher_ref = self._get_teacher_reference(teacher_img, img_A, teacher_mask)
            teacher_nat_ref = self._get_teacher_natural_reference(teacher_img, img_A, teacher_mask, branch="enc")
            if teacher_nat_ref is None:
                teacher_nat_ref = teacher_ref
            teacher_boundary_ref = self._get_boundary_reference(img_A, teacher_img=teacher_img, teacher_ref=teacher_nat_ref)
            teacher_natural_ref = teacher_nat_ref if teacher_nat_ref is not None else teacher_boundary_ref
            if disable_teacher_color_terms and (not luma_only_target_pixel):
                teacher_use_pixel = False


            if teacher_img is not None and teacher_use_pixel:
                 img_Target = teacher_ref if teacher_ref is not None else teacher_img
                 img_C_use = img_C
                 img_Target_use = img_Target
                 if teacher_lowpass and teacher_lowpass_k > 1:
                     img_C_use = self._lowpass_bhwc(img_C_use, teacher_lowpass_k)
                     img_Target_use = self._lowpass_bhwc(img_Target_use, teacher_lowpass_k)

                 face_mask = mask_target_supervise
                 face_mask = self._erode_mask(face_mask, mask_erosion_k)

                 if face_mask is not None:
                     if disable_teacher_color_terms and luma_only_target_pixel:
                         pred_y = self._bgr_to_ycbcr_bhwc(img_C_use)[..., :1]
                         tgt_y = self._bgr_to_ycbcr_bhwc(img_Target_use)[..., :1]
                         face_mask_y = face_mask.unsqueeze(-1)
                         loss_target_pixel = torch.nn.functional.mse_loss(pred_y * face_mask_y, tgt_y * face_mask_y) * 50.0
                     else:
                         face_mask = face_mask.unsqueeze(-1).expand(-1, -1, -1, 3)
                         loss_target_pixel = torch.nn.functional.mse_loss(img_C_use * face_mask, img_Target_use * face_mask) * 50.0
                 else:
                     if disable_teacher_color_terms and luma_only_target_pixel:
                         pred_y = self._bgr_to_ycbcr_bhwc(img_C_use)[..., :1]
                         tgt_y = self._bgr_to_ycbcr_bhwc(img_Target_use)[..., :1]
                         loss_target_pixel = torch.nn.functional.mse_loss(pred_y, tgt_y) * 10.0
                     else:
                         loss_target_pixel = torch.nn.functional.mse_loss(img_C_use, img_Target_use) * 10.0
            elif target_idx >= 0 and len(self.target_data) > target_idx:
                 img_Target = self.target_data[target_idx]

                 face_mask = mask_target_supervise
                 face_mask = self._erode_mask(face_mask, mask_erosion_k)

                 if face_mask is not None:
                     if disable_teacher_color_terms and luma_only_target_pixel:
                         pred_y = self._bgr_to_ycbcr_bhwc(img_C)[..., :1]
                         tgt_y = self._bgr_to_ycbcr_bhwc(img_Target)[..., :1]
                         face_mask_y = face_mask.unsqueeze(-1)
                         loss_target_pixel = torch.nn.functional.mse_loss(pred_y * face_mask_y, tgt_y * face_mask_y) * 50.0
                     else:
                         face_mask = face_mask.unsqueeze(-1).expand(-1, -1, -1, 3)
                         loss_target_pixel = torch.nn.functional.mse_loss(img_C * face_mask, img_Target * face_mask) * 50.0
                 else:
                     if disable_teacher_color_terms and luma_only_target_pixel:
                         pred_y = self._bgr_to_ycbcr_bhwc(img_C)[..., :1]
                         tgt_y = self._bgr_to_ycbcr_bhwc(img_Target)[..., :1]
                         loss_target_pixel = torch.nn.functional.mse_loss(pred_y, tgt_y) * 10.0
                     else:
                         loss_target_pixel = torch.nn.functional.mse_loss(img_C, img_Target) * 10.0


            loss_wrong_id = torch.tensor(0.0).cuda()
            loss_wrong_sim = torch.tensor(0.0).cuda()
            loss_wrong_anchor = torch.tensor(0.0).cuda()
            loss_wrong_sep = torch.tensor(0.0).cuda()
            loss_wrong_c_id = torch.tensor(0.0).cuda()
            loss_wrong_natural = torch.tensor(0.0).cuda()
            loss_spot = torch.tensor(0.0).cuda()
            loss_anon_hard = torch.tensor(0.0).cuda()
            loss_anon_floor = torch.tensor(0.0).cuda()
            loss_ac_rebound = torch.tensor(0.0).cuda()
            sim_C_avoid = torch.tensor(0.0).cuda()
            sim_C_teacher = torch.tensor(0.0).cuda()
            sim_wrong_Ahat = torch.tensor(0.0).cuda()
            sim_C_wrong = torch.tensor(0.0).cuda()
            loss_mid_id = torch.tensor(0.0).cuda()
            sim_C_mid = torch.tensor(0.0).cuda()
            sim_C_B = torch.tensor(0.0).cuda()
            sim_C_Ahat = torch.tensor(0.0).cuda()
            loss_style = torch.tensor(0.0).cuda()
            loss_feature_pixel = torch.tensor(0.0).cuda()
            loss_feature_lpips = torch.tensor(0.0).cuda()
            loss_region_carrier = torch.tensor(0.0).cuda()
            loss_region_luma_stat = torch.tensor(0.0).cuda()
            loss_region_grad_stat = torch.tensor(0.0).cuda()
            loss_region_lowfreq = torch.tensor(0.0).cuda()
            loss_region_source_floor = torch.tensor(0.0).cuda()
            loss_eye_luma = torch.tensor(0.0).cuda()
            loss_eye_spec = torch.tensor(0.0).cuda()
            loss_eye_smooth = torch.tensor(0.0).cuda()
            loss_oral_luma = torch.tensor(0.0).cuda()
            loss_oral_spec = torch.tensor(0.0).cuda()
            loss_oral_smooth = torch.tensor(0.0).cuda()
            loss_oral_darkshift = torch.tensor(0.0).cuda()
            loss_id_balance = torch.tensor(0.0).cuda()
            loss_teacher_avoid = torch.tensor(0.0).cuda()
            loss_tv = torch.tensor(0.0).cuda()
            loss_boundary = torch.tensor(0.0).cuda()
            loss_boundary_teacher = torch.tensor(0.0).cuda()
            loss_nonface_consistency = torch.tensor(0.0).cuda()
            loss_enc_range = torch.tensor(0.0).cuda()
            loss_grad = torch.tensor(0.0).cuda()
            loss_src_l1_away = torch.tensor(0.0).cuda()
            loss_cap_src = torch.tensor(0.0).cuda()
            loss_cap_B = torch.tensor(0.0).cuda()
            loss_dec_ssim = torch.tensor(0.0).cuda()
            loss_dec_lpips = torch.tensor(0.0).cuda()
            loss_dec_floor = torch.tensor(0.0).cuda()
            loss_dec_core = torch.tensor(0.0).cuda()
            loss_dec_boundary = torch.tensor(0.0).cuda()
            loss_dec_range = torch.tensor(0.0).cuda()
            loss_dec_from_enc = torch.tensor(0.0).cuda()
            loss_dec_from_enc_id = torch.tensor(0.0).cuda()
            loss_latent_cycle = torch.tensor(0.0).cuda()
            loss_region_identity_budget = torch.tensor(0.0).cuda()
            loss_identity_direction = torch.tensor(0.0).cuda()
            loss_visible_direction = torch.tensor(0.0).cuda()
            loss_s3_dec_inv_res = torch.tensor(0.0).cuda()
            loss_s3_dec_inv_grad = torch.tensor(0.0).cuda()
            loss_s3_dec_inv_ring = torch.tensor(0.0).cuda()
            loss_geo_enc = torch.tensor(0.0).cuda()
            loss_geo_dec = torch.tensor(0.0).cuda()
            loss_geo_wrong = torch.tensor(0.0).cuda()
            loss_feature_structure_target = torch.tensor(0.0).cuda()
            loss_feature_structure_move = torch.tensor(0.0).cuda()
            loss_feature_structure_outline = torch.tensor(0.0).cuda()
            loss_flame_delta_structure = torch.tensor(0.0).cuda()
            loss_key_margin = torch.tensor(0.0).cuda()
            loss_key_orth = torch.tensor(0.0).cuda()
            loss_key_entropy = torch.tensor(0.0).cuda()
            metric_key_l2 = torch.tensor(0.0).cuda()
            metric_key_cos = torch.tensor(0.0).cuda()
            metric_key_entropy = torch.tensor(0.0).cuda()
            metric_anon_boost = torch.tensor(1.0).cuda()
            metric_anon_raw = torch.tensor(1.0).cuda()
            metric_anon_interval_gate = torch.tensor(1.0).cuda()
            metric_anon_floor_gate = torch.tensor(0.0).cuda()
            metric_anon_overshoot_pressure = torch.tensor(0.0).cuda()
            metric_anon_overshoot_gate = torch.tensor(1.0).cuda()
            metric_key_guard = torch.tensor(1.0).cuda()
            metric_quality_guard = torch.tensor(1.0).cuda()
            metric_recon_boost = torch.tensor(1.0).cuda()
            metric_decode_safety = torch.tensor(0.0).cuda()
            metric_decode_safety_gate = torch.tensor(1.0).cuda()
            metric_decode_safety_recon = torch.tensor(1.0).cuda()
            metric_wrong_guard = torch.tensor(1.0).cuda()
            metric_wrong_nat_boost = torch.tensor(1.0).cuda()
            metric_s1_wrong_anti_a_boost = torch.tensor(1.0).cuda()
            metric_natural_guard = torch.tensor(1.0).cuda()
            metric_natural_recon_boost = torch.tensor(1.0).cuda()
            metric_nonface_guard = torch.tensor(1.0).cuda()
            metric_ac_rebound = torch.tensor(0.0).cuda()
            metric_ac_best = torch.tensor(0.0).cuda()
            metric_ac_rebound_phase = torch.tensor(0.0).cuda()
            metric_ac_rebound_bridge = torch.tensor(0.0).cuda()
            metric_target_guard = torch.tensor(1.0).cuda()
            metric_target_avoid_boost = torch.tensor(1.0).cuda()
            metric_target_phase_guard = torch.tensor(1.0).cuda()
            metric_geo_shift_enc = torch.tensor(0.0).cuda()
            metric_geo_shift_wrong = torch.tensor(0.0).cuda()
            metric_flame_warp_shift = torch.tensor(0.0).cuda()
            metric_feature_structure_gate = torch.tensor(0.0).cuda()
            metric_feature_structure_ca = torch.tensor(0.0).cuda()
            metric_feature_structure_cb = torch.tensor(0.0).cuda()
            metric_feature_structure_outline = torch.tensor(0.0).cuda()
            metric_flame_delta_gate = torch.tensor(0.0).cuda()
            metric_flame_delta_ca = torch.tensor(0.0).cuda()
            metric_flame_delta_cb = torch.tensor(0.0).cuda()
            metric_flame_delta_ratio = torch.tensor(0.0).cuda()
            metric_flame_delta_cos = torch.tensor(0.0).cuda()
            metric_src_l1 = torch.tensor(0.0).cuda()
            metric_nonface_l1 = torch.tensor(0.0).cuda()
            metric_wrong_sep_l1 = torch.tensor(0.0).cuda()
            metric_skin_luma_gap = torch.tensor(0.0).cuda()
            metric_skin_chroma_gap = torch.tensor(0.0).cuda()
            metric_skin_coverage = torch.tensor(0.0).cuda()
            metric_eye_luma_gap = torch.tensor(0.0).cuda()
            metric_eye_spec_peak = torch.tensor(0.0).cuda()
            metric_eye_dark_gap = torch.tensor(0.0).cuda()
            metric_eye_blue_gap = torch.tensor(0.0).cuda()
            metric_eye_shortcut_pressure = torch.tensor(0.0).cuda()
            metric_eye_shortcut_gate = torch.tensor(1.0).cuda()
            metric_eye_cov = torch.tensor(0.0).cuda()
            metric_oral_luma_gap = torch.tensor(0.0).cuda()
            metric_oral_spec_peak = torch.tensor(0.0).cuda()
            metric_oral_artifact_pressure = torch.tensor(0.0).cuda()
            metric_oral_cov = torch.tensor(0.0).cuda()
            metric_feature_cov = torch.tensor(0.0).cuda()
            metric_region_carrier_gate = torch.tensor(1.0).cuda()
            metric_region_change = torch.tensor(0.0).cuda()
            metric_region_lowfreq_change = torch.tensor(0.0).cuda()
            metric_region_teacher_gap = torch.tensor(0.0).cuda()
            metric_region_cov = torch.tensor(0.0).cuda()
            metric_identity_carrier_l1 = torch.tensor(0.0).cuda()
            metric_identity_carrier_rms = torch.tensor(0.0).cuda()
            metric_identity_carrier_max = torch.tensor(0.0).cuda()
            metric_region_identity_l1 = torch.tensor(0.0).cuda()
            metric_region_identity_rms = torch.tensor(0.0).cuda()
            metric_region_identity_max = torch.tensor(0.0).cuda()
            metric_region_identity_tv = torch.tensor(0.0).cuda()
            metric_region_identity_spike = torch.tensor(0.0).cuda()
            metric_latent_cycle_l1 = torch.tensor(0.0).cuda()
            metric_latent_cycle_rms = torch.tensor(0.0).cuda()
            metric_latent_cycle_max = torch.tensor(0.0).cuda()
            metric_latent_encrypt_delta_l1 = torch.tensor(0.0).cuda()
            metric_identity_direction_cos = torch.tensor(0.0).cuda()
            metric_visible_direction_cos = torch.tensor(0.0).cuda()
            metric_visible_direction_mag = torch.tensor(0.0).cuda()
            metric_identity_shortcut_gate = torch.tensor(1.0).cuda()
            metric_identity_stall_gate = torch.tensor(0.0).cuda()
            metric_pair_route_gate = torch.tensor(0.0).cuda()
            metric_pair_route_structure_need = torch.tensor(0.0).cuda()
            metric_pair_route_regress_gate = torch.tensor(0.0).cuda()
            metric_pair_route_clean_gate = torch.tensor(1.0).cuda()
            metric_pair_route_carrier_gate = torch.tensor(1.0).cuda()
            metric_region_decode_gate = torch.tensor(1.0).cuda()
            metric_pair_difficulty = torch.tensor(0.0).cuda()
            metric_pair_teacher_boost = torch.tensor(1.0).cuda()
            metric_pair_natural_boost = torch.tensor(1.0).cuda()
            metric_pair_anon_damp = torch.tensor(1.0).cuda()
            metric_pair_wrong_damp = torch.tensor(1.0).cuda()
            metric_pair_nonface_damp = torch.tensor(1.0).cuda()
            metric_artifact_pressure = torch.tensor(0.0).cuda()
            metric_artifact_natural_boost = torch.tensor(1.0).cuda()
            metric_artifact_teacher_damp = torch.tensor(1.0).cuda()
            metric_artifact_anon_damp = torch.tensor(1.0).cuda()
            metric_artifact_wrong_damp = torch.tensor(1.0).cuda()
            loss_skin_tone = torch.tensor(0.0).cuda()
            loss_chroma_anchor = torch.tensor(0.0).cuda()
            loss_dec_chroma_anchor = torch.tensor(0.0).cuda()
            loss_wrong_chroma_anchor = torch.tensor(0.0).cuda()
            loss_red_balance = torch.tensor(0.0).cuda()
            loss_highlight = torch.tensor(0.0).cuda()
            loss_dec_highlight = torch.tensor(0.0).cuda()
            loss_wrong_highlight = torch.tensor(0.0).cuda()
            loss_color_outlier = torch.tensor(0.0).cuda()
            loss_patch_artifact = torch.tensor(0.0).cuda()
            loss_struct_artifact = torch.tensor(0.0).cuda()
            loss_id_clean_guard = torch.tensor(0.0).cuda()
            loss_wrong_to_c = torch.tensor(0.0).cuda()
            metric_chroma_gap = torch.tensor(0.0).cuda()
            metric_chroma_luma_gap = torch.tensor(0.0).cuda()
            metric_dec_chroma_gap = torch.tensor(0.0).cuda()
            metric_wrong_chroma_gap = torch.tensor(0.0).cuda()
            metric_color_outlier_gap = torch.tensor(0.0).cuda()
            metric_patch_luma_gap = torch.tensor(0.0).cuda()
            metric_patch_grad_gap = torch.tensor(0.0).cuda()
            metric_struct_luma_gap = torch.tensor(0.0).cuda()
            metric_struct_grad_gap = torch.tensor(0.0).cuda()
            metric_struct_edge_gap = torch.tensor(0.0).cuda()
            metric_id_clean_luma_gap = torch.tensor(0.0).cuda()
            metric_id_clean_struct_gap = torch.tensor(0.0).cuda()
            metric_id_clean_color_gap = torch.tensor(0.0).cuda()
            metric_id_clean_highlight_peak = torch.tensor(0.0).cuda()
            metric_id_artifact_pressure = torch.tensor(0.0).cuda()
            metric_wrong_to_c_l1 = torch.tensor(0.0).cuda()
            metric_red_rg = torch.tensor(0.0).cuda()
            metric_red_rb = torch.tensor(0.0).cuda()
            metric_highlight_peak = torch.tensor(0.0).cuda()
            metric_highlight_coverage = torch.tensor(0.0).cuda()
            metric_dec_highlight_peak = torch.tensor(0.0).cuda()
            metric_dec_highlight_coverage = torch.tensor(0.0).cuda()
            metric_wrong_highlight_peak = torch.tensor(0.0).cuda()
            metric_wrong_highlight_coverage = torch.tensor(0.0).cuda()
            metric_wrong_emergency_phase = torch.tensor(0.0).cuda()
            metric_wrong_to_c_safe_gate = torch.tensor(1.0).cuda()
            has_target_supervision = False

            identity_carrier_delta = enc_out.get("identity_carrier_delta", None)
            if torch.is_tensor(identity_carrier_delta):
                carrier_detached = identity_carrier_delta.detach()
                metric_identity_carrier_l1 = carrier_detached.abs().mean()
                metric_identity_carrier_rms = torch.sqrt(carrier_detached.float().pow(2).mean() + 1e-12).to(
                    device=carrier_detached.device,
                    dtype=carrier_detached.dtype,
                )
                metric_identity_carrier_max = carrier_detached.abs().amax()

            region_identity_delta = enc_out.get("region_identity_delta", None)
            if torch.is_tensor(region_identity_delta):
                region_detached = region_identity_delta.detach()
                metric_region_identity_l1 = region_detached.abs().mean()
                metric_region_identity_rms = torch.sqrt(region_detached.float().pow(2).mean() + 1e-12).to(
                    device=region_detached.device,
                    dtype=region_detached.dtype,
                )
                metric_region_identity_max = region_detached.abs().amax()
                if bool(self.config.get("crypto.region_identity_budget_enable", False)):


                    region_abs = region_identity_delta.abs()
                    region_l1_live = region_abs.mean()
                    region_rms_live = torch.sqrt(region_identity_delta.float().pow(2).mean() + 1e-12).to(
                        device=region_identity_delta.device,
                        dtype=region_identity_delta.dtype,
                    )
                    region_max_live = region_abs.amax()
                    min_l1 = max(float(self.config.get("crypto.region_identity_budget_min_l1", 0.0)), 0.0)
                    max_value = max(float(self.config.get("crypto.region_identity_budget_max_value", 0.0)), 0.0)
                    spike_ratio = max(float(self.config.get("crypto.region_identity_budget_spike_ratio", 0.0)), 0.0)
                    tv_weight = max(float(self.config.get("crypto.region_identity_budget_tv_weight", 0.0)), 0.0)
                    max_weight = max(float(self.config.get("crypto.region_identity_budget_max_weight", 0.0)), 0.0)
                    spike_weight = max(float(self.config.get("crypto.region_identity_budget_spike_weight", 0.0)), 0.0)

                    floor_loss = torch.clamp(
                        torch.as_tensor(min_l1, device=region_l1_live.device, dtype=region_l1_live.dtype) - region_l1_live,
                        min=0.0,
                    )
                    max_loss = torch.tensor(0.0, device=region_l1_live.device, dtype=region_l1_live.dtype)
                    if max_value > 0.0:
                        max_loss = torch.clamp(
                            region_max_live - torch.as_tensor(max_value, device=region_l1_live.device, dtype=region_l1_live.dtype),
                            min=0.0,
                        )
                    spike_loss = torch.tensor(0.0, device=region_l1_live.device, dtype=region_l1_live.dtype)
                    if spike_ratio > 0.0:
                        metric_region_identity_spike = (region_max_live / (region_rms_live + 1e-6)).detach()
                        spike_loss = torch.clamp(
                            (region_max_live / (region_rms_live + 1e-6)) - spike_ratio,
                            min=0.0,
                        ) / spike_ratio
                    tv_loss = torch.tensor(0.0, device=region_l1_live.device, dtype=region_l1_live.dtype)
                    if region_identity_delta.shape[-1] > 1:
                        tv_loss = tv_loss + (region_identity_delta[..., :, 1:] - region_identity_delta[..., :, :-1]).abs().mean()
                    if region_identity_delta.shape[-2] > 1:
                        tv_loss = tv_loss + (region_identity_delta[..., 1:, :] - region_identity_delta[..., :-1, :]).abs().mean()
                    metric_region_identity_tv = tv_loss.detach()
                    loss_region_identity_budget = floor_loss + max_weight * max_loss + spike_weight * spike_loss + tv_weight * tv_loss

            latent_src = enc_out.get("precrypto_features_id", None)
            latent_dec = dec_out.get("neural_features_id", None)
            latent_enc = enc_out.get("neural_features_id", None)
            if torch.is_tensor(latent_src) and torch.is_tensor(latent_dec) and latent_src.shape == latent_dec.shape:
                latent_ref = latent_src.detach()
                latent_diff = latent_dec - latent_ref
                loss_latent_cycle = latent_diff.abs().mean()
                latent_detached = latent_diff.detach()
                metric_latent_cycle_l1 = latent_detached.abs().mean()
                metric_latent_cycle_rms = torch.sqrt(latent_detached.float().pow(2).mean() + 1e-12).to(
                    device=latent_detached.device,
                    dtype=latent_detached.dtype,
                )
                metric_latent_cycle_max = latent_detached.abs().amax()
                if torch.is_tensor(latent_enc) and latent_enc.shape == latent_src.shape:
                    metric_latent_encrypt_delta_l1 = (latent_enc.detach() - latent_ref).abs().mean()


            wrong_use_soft_hinge = bool(self.config.get("crypto.wrong_use_soft_hinge", False))
            wrong_soft_hinge_beta = max(float(self.config.get("crypto.wrong_soft_hinge_beta", 8.0)), 1e-6)

            def _wrong_hinge_pos(x):
                if wrong_use_soft_hinge:
                    return F.softplus(x * wrong_soft_hinge_beta) / wrong_soft_hinge_beta
                return torch.clamp(x, min=0.0)

            wrong_guard_only = bool(self.config.get("crypto.wrong_guard_only", False))
            if bool(self.config.get("crypto.path_split_force_wrong_guard", False)):
                wrong_guard_only = True

            def _masked_l1_normalized(x_bhwc, y_bhwc, mask_bhw=None, eps=1e-6):
                diff = torch.abs(x_bhwc - y_bhwc)
                if mask_bhw is None:
                    return diff.mean()
                m = torch.clamp(mask_bhw.float(), min=0.0, max=1.0).unsqueeze(-1)
                num = (diff * m).sum(dim=(1, 2, 3))
                den = torch.clamp(m.sum(dim=(1, 2, 3)), min=eps)
                return (num / den).mean()


            if bool(self.config.get("crypto.enable_feature_guidance", False)):


                feature_use_raw_mask = bool(self.config.get("crypto.feature_use_raw_headmask", True))
                feature_base_mask = mask_head_enc_raw if feature_use_raw_mask else mask_target_supervise
                feature_mask = self._build_feature_focus_mask(feature_base_mask)
                if feature_mask is not None:
                    feature_ref = None
                    if teacher_ref is not None:
                        feature_ref = teacher_ref
                    elif teacher_img is not None:
                        feature_ref = teacher_img
                    elif target_idx >= 0 and len(self.target_data) > target_idx:
                        feature_ref = self.target_data[target_idx]

                    if feature_ref is not None:
                        if feature_ref.shape[0] != img_C.shape[0]:
                            if feature_ref.shape[0] == 1:
                                feature_ref = feature_ref.expand(img_C.shape[0], -1, -1, -1)
                            else:
                                reps = (img_C.shape[0] // feature_ref.shape[0]) + 1
                                feature_ref = feature_ref.repeat(reps, 1, 1, 1)[:img_C.shape[0]]

                        feature_alpha = float(self.config.get("crypto.feature_target_alpha", 0.7))
                        feature_alpha = min(max(feature_alpha, 0.0), 1.0)
                        feature_target = feature_alpha * feature_ref + (1.0 - feature_alpha) * img_A

                        feature_luma_only = bool(
                            disable_teacher_color_terms
                            and self.config.get("crypto.feature_luma_only_when_no_teacher_color", True)
                        )
                        feature_m = torch.clamp(feature_mask.float(), min=0.0, max=1.0)
                        if feature_luma_only:
                            pred_y = self._bgr_to_ycbcr_bhwc(img_C)[..., :1]
                            target_y = self._bgr_to_ycbcr_bhwc(feature_target)[..., :1]
                            feature_m1 = feature_m.unsqueeze(-1)
                            feature_denom = torch.clamp(feature_m1.mean(), min=1e-6)
                            loss_feature_pixel = (
                                torch.abs(pred_y - target_y).mul(feature_m1).mean() / feature_denom
                            )
                        else:
                            feature_m3 = feature_m.unsqueeze(-1).expand(-1, -1, -1, 3)
                            feature_denom = torch.clamp(feature_m3.mean(), min=1e-6)
                            loss_feature_pixel = (
                                torch.abs(img_C - feature_target).mul(feature_m3).mean() / feature_denom
                            )
                        metric_feature_cov = feature_mask.mean().detach()

                        if (
                            (not feature_luma_only)
                            and self.lpips is not None
                            and float(self.config.get("crypto.w_feature_lpips", 0.0)) > 0.0
                        ):
                            feature_m3 = feature_m.unsqueeze(-1).expand(-1, -1, -1, 3)
                            img_C_feat_lp = img_C * feature_m3
                            img_T_feat_lp = feature_target * feature_m3
                            img_C_feat_lp = img_C_feat_lp[..., [2, 1, 0]].permute(0, 3, 1, 2) * 2.0 - 1.0
                            img_T_feat_lp = img_T_feat_lp[..., [2, 1, 0]].permute(0, 3, 1, 2) * 2.0 - 1.0
                            loss_feature_lpips = self.lpips(img_C_feat_lp, img_T_feat_lp).mean()


            if bool(self.config.get("crypto.enable_region_identity_carrier", False)):
                carrier_ref = teacher_ref if teacher_ref is not None else teacher_img
                if carrier_ref is not None and getattr(self, "region_identity_carrier", None) is not None:
                    carrier_mask = mask_target_supervise
                    if bool(self.config.get("crypto.region_carrier_use_raw_headmask", False)):
                        carrier_mask = mask_head_enc_raw
                    if carrier_mask is None:
                        carrier_mask = mask_C_id
                    carrier_out = self.region_identity_carrier(
                        img_C_id_path,
                        img_A,
                        carrier_ref,
                        carrier_mask,
                        config=self.config,
                    )
                    loss_region_carrier = carrier_out["loss"]
                    loss_region_luma_stat = carrier_out["loss_luma_stat"]
                    loss_region_grad_stat = carrier_out["loss_grad_stat"]
                    loss_region_lowfreq = carrier_out["loss_lowfreq"]
                    loss_region_source_floor = carrier_out["loss_source_floor"]
                    loss_visible_direction = carrier_out.get("loss_visible_direction", loss_visible_direction)
                    metric_region_change = carrier_out["region_change"]
                    metric_region_lowfreq_change = carrier_out["region_lowfreq_change"]
                    metric_region_teacher_gap = carrier_out["teacher_gap"]
                    metric_region_cov = carrier_out["coverage"]
                    metric_visible_direction_cos = carrier_out.get("visible_direction_cos", metric_visible_direction_cos)
                    metric_visible_direction_mag = carrier_out.get("visible_direction_mag", metric_visible_direction_mag)

            if self.arcface is not None:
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

                 try:
                     mask_A = mask_A_id
                     mask_C = mask_C_id
                     mask_A_hat = mask_Ahat_id
                     img_C_arc = img_C
                     if bool(self.config.get("crypto.arcface_c_use_final", False)):
                         img_C_arc = img_C_final
                     else:
                         arc_final_alpha = float(self.config.get("crypto.arcface_c_final_alpha", 0.0))
                         arc_final_alpha = min(max(arc_final_alpha, 0.0), 1.0)
                         if arc_final_alpha > 0.0:
                             img_C_arc = (1.0 - arc_final_alpha) * img_C + arc_final_alpha * img_C_final

                     emb_A = ref_emb(img_A, mask_A)
                     emb_C = self.arcface.get_emb(prep(to_rgb(img_C_arc), mask_C))


                     if emb_A is not None and emb_C is not None:

                         sim = self.arcface.compute_sim(emb_A, emb_C)
                         sim_A_C = torch.mean(sim)

                         if away_from_source:
                             away_margin = float(self.config.get("crypto.away_margin", 0.0))
                             loss_away = loss_away + torch.mean(torch.clamp(sim - away_margin, min=0.0))


                         a_c_max = self.config.get("crypto.a_c_max", None)
                         if a_c_max is not None:
                             loss_anon_hard = torch.mean(torch.clamp(sim - float(a_c_max), min=0.0))


                         a_c_min = self.config.get("crypto.a_c_min", None)
                         if a_c_min is not None:
                             loss_anon_floor = torch.mean(torch.clamp(float(a_c_min) - sim, min=0.0))


                         src_cap = self.config.get("crypto.src_cap", None)
                         if src_cap is not None:
                             loss_cap_src = torch.mean(torch.clamp(sim - float(src_cap), min=0.0))


                         emb_B_ref = None
                         if self.mid_B_img is not None:
                             emb_B_ref = ref_emb(self.mid_B_img, None)
                             if emb_B_ref is not None:
                                 if emb_B_ref.shape[0] != emb_C.shape[0]:
                                     emb_B_ref = emb_B_ref.expand(emb_C.shape[0], -1)
                                 sim_A_B = torch.mean(self.arcface.compute_sim(emb_A, emb_B_ref))
                                 sim_C_B = torch.mean(self.arcface.compute_sim(emb_C, emb_B_ref))
                                 b_cap = self.config.get("crypto.b_cap", None)
                                 if b_cap is not None:


                                     b_cap_mode = str(self.config.get("crypto.b_cap_mode", "lower")).lower()
                                     b_cap_val = float(b_cap)
                                     if b_cap_mode in ("upper", "max", "cap"):
                                         loss_cap_B = torch.mean(torch.clamp(sim_C_B - b_cap_val, min=0.0))
                                     else:
                                         loss_cap_B = torch.mean(torch.clamp(b_cap_val - sim_C_B, min=0.0))

                                 if bool(self.config.get("crypto.enable_identity_direction_loss", False)):


                                     dir_target = F.normalize(emb_B_ref.detach() - emb_A.detach(), dim=-1)
                                     dir_pred = F.normalize(emb_C - emb_A.detach(), dim=-1)
                                     dir_cos = (dir_pred * dir_target).sum(dim=-1)
                                     metric_identity_direction_cos = torch.mean(dir_cos).detach()
                                     dir_margin = float(self.config.get("crypto.identity_direction_margin", 0.25))
                                     loss_identity_direction = torch.mean(torch.clamp(dir_margin - dir_cos, min=0.0))


                                 if bool(self.config.get("crypto.enable_id_balance", False)):
                                     id_margin = float(self.config.get("crypto.id_balance_margin", 0.06))
                                     id_b_floor = float(self.config.get("crypto.id_balance_b_floor", 0.48))
                                     id_a_floor = float(self.config.get("crypto.id_balance_a_floor", 0.22))
                                     id_a_weight = float(self.config.get("crypto.id_balance_a_weight", 0.45))
                                     loss_id_balance = torch.clamp((sim_A_C + id_margin) - sim_C_B, min=0.0)
                                     if id_b_floor > 0.0:
                                         loss_id_balance = loss_id_balance + torch.clamp(id_b_floor - sim_C_B, min=0.0)
                                     if id_a_floor > 0.0 and id_a_weight > 0.0:
                                         loss_id_balance = loss_id_balance + id_a_weight * torch.clamp(
                                             id_a_floor - sim_A_C, min=0.0
                                         )


                         if teacher_img is not None and teacher_use_id:

                             img_teacher_id = teacher_ref if teacher_ref is not None else teacher_img
                             emb_target = ref_emb(img_teacher_id, None)
                             if emb_target is not None:
                                 if emb_target.shape[0] != emb_C.shape[0]:
                                     emb_target = emb_target.expand(emb_C.shape[0], -1)
                                 sim_A_target = torch.mean(self.arcface.compute_sim(emb_A, emb_target))
                                 sim_target = self.arcface.compute_sim(emb_C, emb_target)
                                 sim_C_target = torch.mean(sim_target)
                                 loss_target_id = 1.0 - torch.mean(sim_target)
                                 has_target_supervision = True


                         use_mid_id = self.mid_B_img is not None and self.config.get("crypto.use_mid_id", True)
                         if use_mid_id and (bool(self.config.get("crypto.mid_id_always_on", False)) or not has_target_supervision):
                             emb_B = emb_B_ref
                             if emb_B is not None:
                                 alpha = float(self.config.get("crypto.mid_alpha", 0.5))
                                 emb_mid = torch.nn.functional.normalize(
                                     (1.0 - alpha) * emb_A + alpha * emb_B, dim=-1
                                 )
                                 sim_mid = self.arcface.compute_sim(emb_C, emb_mid)
                                 sim_C_mid = torch.mean(sim_mid)
                                 loss_mid_id = 1.0 - torch.mean(sim_mid)
                                 if not has_target_supervision:

                                     sim_C_target = sim_C_mid
                                     has_target_supervision = True
                         if (not has_target_supervision) and target_idx >= 0 and len(self.target_data) > target_idx:

                             img_Target_AF = self.target_data[target_idx]

                             emb_target = ref_emb(img_Target_AF, None)
                             if emb_target is not None:
                                 if emb_target.shape[0] != emb_C.shape[0]:
                                     emb_target = emb_target.expand(emb_C.shape[0], -1)
                                 sim_A_target = torch.mean(self.arcface.compute_sim(emb_A, emb_target))
                                 sim_target = self.arcface.compute_sim(emb_C, emb_target)
                                 sim_C_target = torch.mean(sim_target)
                                 loss_target_id = 1.0 - torch.mean(sim_target)
                                 has_target_supervision = True
                         elif teacher_img is not None and (not teacher_use_id):

                             img_teacher_id = teacher_ref if teacher_ref is not None else teacher_img
                             emb_target = ref_emb(img_teacher_id, None)
                             if emb_target is not None:
                                 if emb_target.shape[0] != emb_C.shape[0]:
                                     emb_target = emb_target.expand(emb_C.shape[0], -1)
                                 sim_A_target = torch.mean(self.arcface.compute_sim(emb_A, emb_target))
                                 sim_target = self.arcface.compute_sim(emb_C, emb_target)
                                 sim_C_target = torch.mean(sim_target)

                         if teacher_img is not None:
                             emb_teacher = ref_emb(teacher_img, None)
                             if emb_teacher is not None:
                                 if emb_teacher.shape[0] != emb_C.shape[0]:
                                     emb_teacher = emb_teacher.expand(emb_C.shape[0], -1)
                                 sim_teacher = self.arcface.compute_sim(emb_C, emb_teacher)
                                 sim_C_teacher = torch.mean(sim_teacher)
                                 teacher_avoid_margin = float(self.config.get("crypto.teacher_avoid_margin", 1.0))
                                 loss_teacher_avoid = torch.mean(torch.clamp(sim_teacher - teacher_avoid_margin, min=0.0))


                         emb_A_hat = self.arcface.get_emb(prep(to_rgb(img_A_hat), mask_A_hat))
                         if emb_A_hat is not None:
                             sim_cycle = self.arcface.compute_sim(emb_A, emb_A_hat)
                             sim_A_Ahat_raw = torch.mean(sim_cycle)
                             sim_A_Ahat = sim_A_Ahat_raw
                             loss_cycle_id = 1.0 - sim_A_Ahat_raw
                             sim_c_ahat = self.arcface.compute_sim(emb_C.detach(), emb_A_hat)
                             sim_C_Ahat = torch.mean(sim_c_ahat)


                             if bool(self.config.get("crypto.arcface_recovery_diagnostics", True)):
                                 emb_A_hat_samecrop = ref_emb(img_A_hat, mask_A)
                                 if emb_A_hat_samecrop is not None:
                                     sim_samecrop = self.arcface.compute_sim(emb_A, emb_A_hat_samecrop)
                                     sim_A_Ahat_samecrop = torch.mean(sim_samecrop)
                                     if bool(self.config.get("crypto.arcface_recovery_main_samecrop", True)):
                                         sim_A_Ahat = sim_A_Ahat_samecrop
                                         loss_cycle_id = 1.0 - sim_A_Ahat_samecrop
                                     sim_A_Ahat_crop_gap = (
                                         sim_A_Ahat_samecrop.detach() - sim_A_Ahat_raw.detach()
                                     )
                             if bool(self.config.get("crypto.arcface_recovery_nomask", False)):
                                 emb_A_nomask = ref_emb(img_A, None)
                                 emb_A_hat_nomask = ref_emb(img_A_hat, None)
                                 if emb_A_nomask is not None and emb_A_hat_nomask is not None:
                                     sim_A_Ahat_nomask = torch.mean(
                                         self.arcface.compute_sim(emb_A_nomask, emb_A_hat_nomask)
                                     )
                             dec_enc_id_max = self.config.get("crypto.dec_enc_id_max", None)
                             if dec_enc_id_max is not None:
                                 loss_dec_from_enc_id = torch.mean(
                                     torch.clamp(
                                         sim_c_ahat - float(dec_enc_id_max),
                                         min=0.0,
                                     )
                                 )
                             dec_sim_floor = self.config.get("crypto.dec_sim_floor", None)
                             if dec_sim_floor is not None:
                                 loss_dec_floor = torch.mean(
                                     torch.clamp(float(dec_sim_floor) - sim_cycle, min=0.0)
                                 )


                         if len(self.avoid_data) > 0:
                             sims = []
                             for img_avoid in self.avoid_data:
                                 emb_avoid = ref_emb(img_avoid, None)
                                 if emb_avoid is None:
                                     continue
                                 if emb_avoid.shape[0] != emb_C.shape[0]:
                                     emb_avoid = emb_avoid.expand(emb_C.shape[0], -1)
                                 sim_avoid = self.arcface.compute_sim(emb_C, emb_avoid)
                                 sims.append(torch.mean(sim_avoid))
                             if len(sims) > 0:
                                 sim_C_avoid = torch.mean(torch.stack(sims))
                                 avoid_margin = float(self.config.get("crypto.avoid_margin", 0.0))
                                 loss_away = loss_away + torch.mean(torch.clamp(sim_C_avoid - avoid_margin, min=0.0))


                         if wrong_out is not None:
                             emb_wrong = self.arcface.get_emb(prep(to_rgb(img_wrong), mask_wrong_supervise))
                             if emb_wrong is not None:
                                 sim_wrong = self.arcface.compute_sim(emb_A, emb_wrong)
                                 sim_A_wrong = torch.mean(sim_wrong)
                                 wrong_id_margin = float(self.config.get("crypto.wrong_id_margin", 0.2))
                                 loss_wrong_id = torch.mean(_wrong_hinge_pos(sim_A_wrong - wrong_id_margin))
                                 sim_C_wrong = torch.mean(self.arcface.compute_sim(emb_C.detach(), emb_wrong))
                                 if emb_A_hat is not None:
                                     sim_wrong_Ahat = torch.mean(self.arcface.compute_sim(emb_A_hat.detach(), emb_wrong))
                                     wrong_sim_margin = float(self.config.get("crypto.wrong_sim_margin", 0.2))
                                     loss_wrong_sim = torch.mean(_wrong_hinge_pos(sim_wrong_Ahat - wrong_sim_margin))
                                 if not wrong_guard_only:
                                     wrong_c_id_margin = float(self.config.get("crypto.wrong_c_id_margin", 0.75))
                                     loss_wrong_c_id = torch.mean(_wrong_hinge_pos(sim_C_wrong - wrong_c_id_margin))
                 except Exception as e:
                     print(f"[Warning] ArcFace computation failed: {e}")


            if wrong_out is not None:
                face_mask_wrong_bhw = mask_wrong_supervise
                diff = _masked_l1_normalized(img_wrong, img_A, face_mask_wrong_bhw)

                margin = self.config.get("crypto.wrong_margin", 0.12)
                loss_wrong_key = _wrong_hinge_pos(margin - diff)

                if not wrong_guard_only:


                    anchor_margin = float(self.config.get("crypto.wrong_anchor_margin", 0.08))
                    diff_wrong_c = _masked_l1_normalized(img_wrong, img_C_guard.detach(), face_mask_wrong_bhw)
                    loss_wrong_anchor = _wrong_hinge_pos(anchor_margin - diff_wrong_c)


                    wrong_sep_mask = face_mask_wrong_bhw
                    if wrong_sep_mask is None:
                        if region_wrong is not None:
                            wrong_sep_mask = region_wrong["raw"]
                        elif enc_out.get("raster_headmask", None) is not None:
                            wrong_sep_mask = enc_out.get("raster_headmask")
                        elif "head" in self.mask:
                            wrong_sep_mask = self.mask["head"]
                    if wrong_sep_mask is not None:
                        wrong_sep_mask = torch.clamp(wrong_sep_mask.float(), min=0.0, max=1.0)
                        if bool(self.config.get("crypto.wrong_sep_use_focus_mask", True)):
                            if region_wrong is not None and region_wrong.get("core", None) is not None:
                                wrong_sep_mask = region_wrong["core"]
                            else:
                                focused_wrong_sep = self._focus_crypto_mask(wrong_sep_mask)
                                if focused_wrong_sep is not None:
                                    wrong_sep_mask = focused_wrong_sep
                        if bool(self.config.get("crypto.wrong_sep_use_transition_mask", False)) and region_wrong is not None:
                            wrong_sep_mask = _merge_masks(wrong_sep_mask, region_wrong.get("transition", None))
                        wrong_sep_erode_k = int(self.config.get("crypto.wrong_sep_erode_k", 1))
                        wrong_sep_mask = self._erode_mask(wrong_sep_mask, wrong_sep_erode_k)
                    if wrong_sep_mask is not None:
                        metric_wrong_sep_l1 = _masked_l1_normalized(img_wrong, img_C_guard.detach(), wrong_sep_mask)
                    else:
                        metric_wrong_sep_l1 = _masked_l1_normalized(img_wrong, img_C_guard.detach(), None)
                    wrong_sep_margin = float(self.config.get("crypto.wrong_sep_margin", 0.08))
                    loss_wrong_sep = _wrong_hinge_pos(wrong_sep_margin - metric_wrong_sep_l1)


                wrong_tv_preblur_k = int(self.config.get("crypto.wrong_tv_preblur_k", 3))
                img_wrong_reg = img_wrong_nat if img_wrong_nat is not None else img_wrong
                if wrong_tv_preblur_k > 1:
                    k = wrong_tv_preblur_k if wrong_tv_preblur_k % 2 == 1 else wrong_tv_preblur_k + 1
                    img_wrong_reg = gaussian_blur2d(
                        img_wrong_reg.permute(0, 3, 1, 2), (k, k), (1.0, 1.0)
                    ).permute(0, 2, 3, 1)
                loss_wrong_natural = (
                    self._tv_loss_bhwc(img_wrong_reg, face_mask_wrong_bhw)
                    + self._range_penalty_bhwc(img_wrong_reg, face_mask_wrong_bhw)
                )


                if wrong_to_c_enable:
                    wrong_to_c_mask = face_mask_wrong_bhw
                    if wrong_to_c_mask is None and region_wrong is not None:
                        wrong_to_c_mask = region_wrong.get("raw", None)
                    if bool(self.config.get("crypto.wrong_to_c_use_transition_mask", True)) and region_wrong is not None:
                        wrong_to_c_mask = _merge_masks(wrong_to_c_mask, region_wrong.get("transition", None))
                    wrong_to_c_erode_k = int(self.config.get("crypto.wrong_to_c_erode_k", 1))
                    wrong_to_c_mask = self._erode_mask(wrong_to_c_mask, wrong_to_c_erode_k)
                    wrong_to_c_ref = img_C_final.detach()
                    loss_wrong_to_c = _masked_l1_normalized(img_wrong, wrong_to_c_ref, wrong_to_c_mask)
                    metric_wrong_to_c_l1 = loss_wrong_to_c.detach()


                feat_wrong = wrong_out.get("neural_features_id", None)
                feat_dec = dec_out.get("neural_features_id", None)
                if feat_wrong is not None and feat_dec is not None and feat_wrong.shape == feat_dec.shape:
                    feat_diff = torch.mean(torch.abs(feat_wrong - feat_dec.detach()))
                    feat_scale = torch.mean(torch.abs(feat_dec.detach())) + 1e-4
                    metric_wrong_feature_l1 = feat_diff / feat_scale
                    feat_margin = float(self.config.get("crypto.wrong_feature_sep_margin", 0.16))
                    loss_wrong_feature_sep = _wrong_hinge_pos(feat_margin - metric_wrong_feature_l1)


            if key is not None:
                key_n = F.normalize(key, dim=-1)
                prob = torch.softmax(torch.abs(key_n), dim=-1)
                entropy = -torch.sum(prob * torch.log(prob + 1e-8), dim=-1)
                metric_key_entropy = torch.mean(entropy / np.log(float(key_n.shape[-1])))
                key_entropy_target = float(self.config.get("crypto.key_entropy_target", 0.85))
                loss_key_entropy = torch.clamp(key_entropy_target - metric_key_entropy, min=0.0)

                if key_wrong is not None:
                    key_wrong_n = F.normalize(key_wrong, dim=-1)
                    metric_key_cos = torch.mean(torch.sum(key_n * key_wrong_n, dim=-1))
                    metric_key_l2 = torch.mean(torch.linalg.norm(key_n - key_wrong_n, dim=-1))
                    key_margin = float(self.config.get("crypto.key_margin", 1.2))
                    key_cos_margin = float(self.config.get("crypto.key_cos_margin", 0.0))
                    loss_key_margin = torch.clamp(key_margin - metric_key_l2, min=0.0)
                    loss_key_orth = torch.clamp(metric_key_cos - key_cos_margin, min=0.0)


                    if self.config.get("crypto.adaptive_key_guard", True):
                        key_guard_l2 = float(self.config.get("crypto.adaptive_key_guard_l2", key_margin))
                        key_guard_cos = float(self.config.get("crypto.adaptive_key_guard_cos", 0.35))
                        key_guard_min = float(self.config.get("crypto.adaptive_key_guard_min", 0.55))
                        key_guard_l2 = max(key_guard_l2, 1e-6)
                        key_guard_cos = min(max(key_guard_cos, -0.99), 0.99)
                        l2_ratio = torch.clamp(metric_key_l2.detach() / key_guard_l2, min=0.0, max=1.0)
                        cos_margin = max(1e-6, 1.0 - key_guard_cos)
                        cos_ratio = torch.clamp((1.0 - metric_key_cos.detach()) / cos_margin, min=0.0, max=1.0)
                        metric_key_guard = torch.clamp(torch.minimum(l2_ratio, cos_ratio), min=key_guard_min, max=1.0)


            monitor_mask = mask_dec_supervise
            if monitor_mask is not None:
                m3 = monitor_mask.unsqueeze(-1).expand(-1, -1, -1, 3)
                img_A_hat_mon = img_A_hat * m3
                img_A_mon = img_A * m3

                img_A_hat_ssim = img_A_hat_mon + (1.0 - m3)
                img_A_ssim = img_A_mon + (1.0 - m3)
                rgb_obj_monitor = torch.nn.functional.l1_loss(img_A_hat_mon, img_A_mon)
            else:
                img_A_hat_ssim = img_A_hat
                img_A_ssim = img_A
                rgb_obj_monitor = torch.nn.functional.l1_loss(img_A_hat, img_A)
            ssim_obj_monitor = 1.0 - ssim(
                img_A_hat_ssim.permute((0, 3, 1, 2)),
                img_A_ssim.permute((0, 3, 1, 2)),
            )


            loss_dec_ssim = 1.0 - ssim(
                img_A_hat_ssim.permute((0, 3, 1, 2)),
                img_A_ssim.permute((0, 3, 1, 2)),
            )


            dec_from_enc_margin = float(self.config.get("crypto.dec_enc_margin", 0.0))
            if dec_from_enc_margin > 0:
                dec_sep_mask = mask_dec_supervise
                if dec_sep_mask is not None:
                    dec_sep_mask = dec_sep_mask.unsqueeze(-1).expand(-1, -1, -1, 3)
                    diff_dec_enc = torch.nn.functional.l1_loss(
                        img_A_hat * dec_sep_mask, img_C_guard.detach() * dec_sep_mask
                    )
                else:
                    diff_dec_enc = torch.nn.functional.l1_loss(img_A_hat, img_C_guard.detach())
                loss_dec_from_enc = torch.clamp(dec_from_enc_margin - diff_dec_enc, min=0.0)
            if self.lpips is not None:
                img_Ah_lp = img_A_hat
                img_A_lp = img_A
                if monitor_mask is not None:
                    m_lp = monitor_mask.unsqueeze(-1).expand(-1, -1, -1, 3)
                    img_Ah_lp = img_Ah_lp * m_lp
                    img_A_lp = img_A_lp * m_lp
                img_Ah_lp = img_Ah_lp[..., [2, 1, 0]].permute(0, 3, 1, 2) * 2.0 - 1.0
                img_A_lp = img_A_lp[..., [2, 1, 0]].permute(0, 3, 1, 2) * 2.0 - 1.0
                loss_dec_lpips = self.lpips(img_Ah_lp, img_A_lp).mean()


            dec_core_mask = region_dec.get("core", None)
            if dec_core_mask is None:
                dec_core_mask = mask_head_dec_raw
            if dec_core_mask is None:
                dec_core_mask = mask_head_A_raw
            if dec_core_mask is not None and bool(self.config.get("crypto.dec_core_use_focus_mask", True)):
                focused_dec_core = self._focus_crypto_mask(dec_core_mask)
                if focused_dec_core is not None:
                    dec_core_mask = focused_dec_core
            dec_core_erode_k = int(self.config.get("crypto.dec_core_erode_k", 1))
            dec_core_mask = self._erode_mask(dec_core_mask, dec_core_erode_k)
            if dec_core_mask is not None:
                dec_core_m3 = dec_core_mask.unsqueeze(-1).expand(-1, -1, -1, 3)
                loss_dec_core = torch.nn.functional.l1_loss(img_A_hat_core * dec_core_m3, img_A * dec_core_m3)
            else:
                loss_dec_core = torch.nn.functional.l1_loss(img_A_hat_core, img_A)


            strict_face_only = bool(self.config.get("crypto.strict_face_encrypt_only", False))
            dec_img_reg = dec_out.get("render_fuse", img_A_hat)
            if b3_enable:
                dec_img_reg = img_A_hat
            dec_mask_reg = dec_out.get("raster_headmask", None) if exclude_hair_loss else dec_out.get("fullmask", None)
            if strict_face_only or self.config.get("crypto.reduce_nonface_interference", False):
                dec_img_reg = dec_out.get("render_face", img_A_hat)
                dec_mask_reg = mask_dec_supervise
            else:
                if dec_mask_reg is None:
                    dec_mask_reg = dec_out.get("raster_headmask", None)
                if dec_mask_reg is None and "head" in self.mask:
                    dec_mask_reg = self.mask["head"]

            dec_mask_erosion_k = int(self.config.get("crypto.dec_mask_erosion", 1))
            max_dec_erode_global = int(self.config.get("crypto.max_dec_mask_erosion", 2))
            if max_dec_erode_global > 0:
                dec_mask_erosion_k = min(dec_mask_erosion_k, max_dec_erode_global)
            if self.config.get("pipe.use_hair", False):
                max_dec_erode_hair = int(self.config.get("crypto.max_dec_mask_erosion_when_hair", 1))
                dec_mask_erosion_k = min(dec_mask_erosion_k, max_dec_erode_hair)
            dec_mask_reg = self._erode_mask(dec_mask_reg, dec_mask_erosion_k)

            loss_dec_range = self._range_penalty_bhwc(dec_img_reg, dec_mask_reg)
            dec_spot_scale = float(self.config.get("crypto.dec_spot_scale", 0.5))
            if dec_spot_scale > 0:
                loss_dec_range = loss_dec_range + dec_spot_scale * self._spot_penalty_bhwc(dec_img_reg, dec_mask_reg)

            dec_boundary_k = int(self.config.get("crypto.dec_boundary_k", self.config.get("crypto.boundary_k", 5)))
            dec_ring = self._boundary_ring(dec_mask_reg, dec_boundary_k)
            if dec_ring is not None:
                dec_ring3 = dec_ring.unsqueeze(-1).expand(-1, -1, -1, 3)
                loss_dec_boundary = torch.nn.functional.l1_loss(dec_img_reg * dec_ring3, img_A * dec_ring3)


            if s3_strong_enable:
                enc_residual = img_C_id - img_A
                dec_residual = img_A_hat_core - img_C_final.detach()
                inv_target = -enc_residual.detach()

                inv_mask = dec_core_mask if dec_core_mask is not None else region_enc.get("core", None)
                if inv_mask is not None:
                    inv_m3 = inv_mask.unsqueeze(-1).expand(-1, -1, -1, 3)
                    inv_denom = torch.clamp(inv_m3.mean(), min=1e-6)
                    loss_s3_dec_inv_res = (
                        torch.abs((dec_residual - inv_target) * inv_m3).mean() / inv_denom
                    )
                else:
                    loss_s3_dec_inv_res = torch.nn.functional.l1_loss(dec_residual, inv_target)

                loss_s3_dec_inv_grad = self._grad_match_loss_bhwc(
                    dec_residual, inv_target, inv_mask
                )

                inv_ring_mask = region_dec.get("transition", None)
                if inv_ring_mask is None:
                    inv_ring_mask = region_enc.get("transition", None)
                if inv_ring_mask is not None:
                    inv_ring3 = inv_ring_mask.unsqueeze(-1).expand(-1, -1, -1, 3)
                    inv_ring_denom = torch.clamp(inv_ring3.mean(), min=1e-6)
                    loss_s3_dec_inv_ring = (
                        torch.abs((dec_residual - inv_target) * inv_ring3).mean() / inv_ring_denom
                    )
                else:
                    loss_s3_dec_inv_ring = loss_s3_dec_inv_res


            if self.lpips is not None:
                img_Target = None
                if teacher_img is not None:
                    img_Target = teacher_ref if teacher_ref is not None else teacher_img
                elif target_idx >= 0 and len(self.target_data) > target_idx:
                    img_Target = self.target_data[target_idx]
                    if img_Target.shape[0] != img_C.shape[0]:
                        img_Target = img_Target.expand(img_C.shape[0], -1, -1, -1)
                if img_Target is not None:
                    img_C_lp = img_C_nat_path
                    img_T_lp = img_Target
                    if teacher_img is not None and lpips_lowpass and lpips_lowpass_k > 1:
                        img_C_lp = self._lowpass_bhwc(img_C_lp, lpips_lowpass_k)
                        img_T_lp = self._lowpass_bhwc(img_T_lp, lpips_lowpass_k)
                    face_mask_lp = mask_target_supervise
                    face_mask_lp = self._erode_mask(face_mask_lp, mask_erosion_k)
                    if face_mask_lp is not None:
                        face_mask_lp = face_mask_lp.unsqueeze(-1).expand(-1, -1, -1, 3)
                        img_C_lp = img_C_lp * face_mask_lp
                        img_T_lp = img_T_lp * face_mask_lp


                    if disable_teacher_color_terms and bool(
                        self.config.get("crypto.lpips_luma_only_when_no_teacher_color", True)
                    ):
                        img_C_lp = self._bgr_to_ycbcr_bhwc(img_C_lp)[..., :1].expand(-1, -1, -1, 3)
                        img_T_lp = self._bgr_to_ycbcr_bhwc(img_T_lp)[..., :1].expand(-1, -1, -1, 3)
                    else:
                        img_C_lp = img_C_lp[..., [2, 1, 0]]
                        img_T_lp = img_T_lp[..., [2, 1, 0]]
                    img_C_lp = img_C_lp.permute(0, 3, 1, 2) * 2.0 - 1.0
                    img_T_lp = img_T_lp.permute(0, 3, 1, 2) * 2.0 - 1.0
                    loss_lpips = self.lpips(img_C_lp, img_T_lp).mean()


            if teacher_img is not None and (not disable_teacher_color_terms):
                w_style = float(self.config.get("crypto.w_style", 0.0))
                if w_style > 0:
                    img_Target = teacher_natural_ref if teacher_natural_ref is not None else (teacher_nat_ref if teacher_nat_ref is not None else (teacher_ref if teacher_ref is not None else teacher_img))
                    img_C_style = img_C_nat_path
                    img_T_style = img_Target
                    if teacher_lowpass and teacher_lowpass_k > 1:
                        img_C_style = self._lowpass_bhwc(img_C_style, teacher_lowpass_k)
                        img_T_style = self._lowpass_bhwc(img_T_style, teacher_lowpass_k)

                    face_mask_style = mask_target_supervise
                    face_mask_style = self._erode_mask(face_mask_style, mask_erosion_k)

                    if face_mask_style is not None:
                        m = face_mask_style.unsqueeze(-1)

                        denom = torch.clamp(m.sum(dim=(1, 2)), min=1.0)
                        mean_C = (img_C_style * m).sum(dim=(1, 2)) / denom
                        mean_T = (img_T_style * m).sum(dim=(1, 2)) / denom
                        var_C = ((img_C_style - mean_C[:, None, None, :]) ** 2 * m).sum(dim=(1, 2)) / denom
                        var_T = ((img_T_style - mean_T[:, None, None, :]) ** 2 * m).sum(dim=(1, 2)) / denom
                        std_C = torch.sqrt(torch.clamp(var_C, min=1e-6))
                        std_T = torch.sqrt(torch.clamp(var_T, min=1e-6))
                        loss_style = torch.mean(torch.abs(mean_C - mean_T) + torch.abs(std_C - std_T))


            face_mask_reg = mask_natural_reg
            face_mask_reg = self._erode_mask(face_mask_reg, mask_erosion_k)

            tv_preblur_k = int(self.config.get("crypto.tv_preblur_k", 0))
            img_C_reg = img_C_nat
            if tv_preblur_k and tv_preblur_k > 1:
                k = tv_preblur_k if tv_preblur_k % 2 == 1 else tv_preblur_k + 1
                img_C_reg = gaussian_blur2d(img_C_reg.permute(0, 3, 1, 2), (k, k), (1.0, 1.0)).permute(0, 2, 3, 1)
            loss_tv = self._tv_loss_bhwc(img_C_reg, face_mask_reg)

            boundary_k = int(self.config.get("crypto.boundary_k", 5))
            boundary_base_mask = face_mask_reg
            if b2_enable and region_enc is not None:
                boundary_base_mask = region_enc.get("transition", None)
                if boundary_base_mask is None:
                    boundary_base_mask = face_mask_reg
            ring = self._boundary_ring(boundary_base_mask, boundary_k)
            if ring is not None:
                ring3 = ring.unsqueeze(-1).expand(-1, -1, -1, 3)
                boundary_ref = self._get_boundary_reference(img_A, teacher_img=teacher_img, teacher_ref=teacher_ref)
                if boundary_ref.shape[0] != img_C.shape[0]:
                    if boundary_ref.shape[0] == 1:
                        boundary_ref = boundary_ref.expand(img_C.shape[0], -1, -1, -1)
                    else:
                        reps = (img_C.shape[0] // boundary_ref.shape[0]) + 1
                        boundary_ref = boundary_ref.repeat(reps, 1, 1, 1)[:img_C.shape[0]]
                loss_boundary = torch.nn.functional.l1_loss(img_C_nat * ring3, boundary_ref * ring3)
                if (teacher_natural_ref is not None) and (not disable_teacher_color_terms):
                    boundary_teacher_ref = teacher_boundary_ref if teacher_boundary_ref is not None else teacher_natural_ref
                    if boundary_teacher_ref.shape[0] != img_C.shape[0]:
                        if boundary_teacher_ref.shape[0] == 1:
                            boundary_teacher_ref = boundary_teacher_ref.expand(img_C.shape[0], -1, -1, -1)
                        else:
                            reps = (img_C.shape[0] // boundary_teacher_ref.shape[0]) + 1
                            boundary_teacher_ref = boundary_teacher_ref.repeat(reps, 1, 1, 1)[:img_C.shape[0]]
                    loss_boundary_teacher = torch.nn.functional.l1_loss(img_C_nat * ring3, boundary_teacher_ref * ring3)


            if self.config.get("crypto.enable_fuse_boundary_loss", True):
                seam_mask = enc_out.get("raster_headmask", None) if exclude_hair_loss else enc_out.get("fullmask", None)
                if seam_mask is None:
                    seam_mask = enc_out.get("raster_headmask", None)
                seam_erosion_k = int(self.config.get("crypto.seam_erosion_k", 0))
                seam_mask = self._erode_mask(seam_mask, seam_erosion_k)
                seam_ring = self._boundary_ring(seam_mask, boundary_k)
                if seam_ring is not None:
                    seam_ring3 = seam_ring.unsqueeze(-1).expand(-1, -1, -1, 3)
                    seam_ref = self._get_boundary_reference(img_A, teacher_img=teacher_img, teacher_ref=teacher_ref)
                    if seam_ref.shape[0] != img_C_seam_route.shape[0]:
                        if seam_ref.shape[0] == 1:
                            seam_ref = seam_ref.expand(img_C_seam_route.shape[0], -1, -1, -1)
                        else:
                            reps = (img_C_seam_route.shape[0] // seam_ref.shape[0]) + 1
                            seam_ref = seam_ref.repeat(reps, 1, 1, 1)[:img_C_seam_route.shape[0]]
                    seam_scale = float(self.config.get("crypto.fuse_boundary_scale", 1.0))
                    loss_boundary = loss_boundary + seam_scale * torch.nn.functional.l1_loss(
                        img_C_seam_route * seam_ring3, seam_ref * seam_ring3
                    )
                    if (teacher_natural_ref is not None) and (not disable_teacher_color_terms):
                        seam_teacher_ref = teacher_boundary_ref if teacher_boundary_ref is not None else teacher_natural_ref
                        if seam_teacher_ref.shape[0] != img_C_seam_route.shape[0]:
                            if seam_teacher_ref.shape[0] == 1:
                                seam_teacher_ref = seam_teacher_ref.expand(img_C_seam_route.shape[0], -1, -1, -1)
                            else:
                                reps = (img_C_seam_route.shape[0] // seam_teacher_ref.shape[0]) + 1
                                seam_teacher_ref = seam_teacher_ref.repeat(reps, 1, 1, 1)[:img_C_seam_route.shape[0]]
                        loss_boundary_teacher = loss_boundary_teacher + seam_scale * torch.nn.functional.l1_loss(
                            img_C_seam_route * seam_ring3, seam_teacher_ref * seam_ring3
                        )


                    if b2_enable and b2_dark_seam_scale > 0.0:
                        seam_dark_ref = teacher_ref if teacher_ref is not None else img_A
                        loss_boundary = loss_boundary + b2_dark_seam_scale * self._dark_shift_penalty_bhwc(
                            img_C_seam_route, seam_dark_ref, seam_ring, margin=b2_dark_margin
                        )


            if bool(self.config.get("crypto.enable_skin_tone_consistency", False)):
                skin_ref = img_A
                if (not disable_teacher_color_terms) and teacher_ref is not None:
                    skin_teacher_alpha = float(self.config.get("crypto.skin_tone_ref_teacher_alpha", 0.20))
                    skin_teacher_alpha = min(max(skin_teacher_alpha, 0.0), 1.0)
                    if skin_teacher_alpha > 0.0:
                        if teacher_ref.shape[0] != img_A.shape[0]:
                            if teacher_ref.shape[0] == 1:
                                skin_teacher = teacher_ref.expand(img_A.shape[0], -1, -1, -1)
                            else:
                                reps = (img_A.shape[0] // teacher_ref.shape[0]) + 1
                                skin_teacher = teacher_ref.repeat(reps, 1, 1, 1)[:img_A.shape[0]]
                        else:
                            skin_teacher = teacher_ref
                        skin_ref = (1.0 - skin_teacher_alpha) * img_A + skin_teacher_alpha * skin_teacher
                loss_skin_tone, metric_skin_luma_gap, metric_skin_chroma_gap, metric_skin_coverage = (
                    self._skin_tone_consistency_loss_bhwc(
                        img_C_nat,
                        skin_ref,
                        face_mask_reg,
                    )
                )


            if bool(self.config.get("crypto.enable_chroma_anchor", True)):
                chroma_ref = img_A
                if (not disable_teacher_color_terms) and teacher_ref is not None:
                    chroma_teacher_alpha = float(self.config.get("crypto.chroma_anchor_ref_teacher_alpha", 0.0))
                    chroma_teacher_alpha = min(max(chroma_teacher_alpha, 0.0), 1.0)
                    if chroma_teacher_alpha > 0.0:
                        chroma_teacher = self._match_batch_bhwc(teacher_ref, img_A.shape[0])
                        chroma_ref = (1.0 - chroma_teacher_alpha) * img_A + chroma_teacher_alpha * chroma_teacher

                chroma_mask_enc = face_mask_reg if face_mask_reg is not None else mask_target_supervise
                loss_chroma_anchor, metric_chroma_gap, metric_chroma_luma_gap = self._chroma_anchor_loss_bhwc(
                    img_C_natural_route,
                    chroma_ref,
                    chroma_mask_enc,
                    include_luma=bool(self.config.get("crypto.chroma_anchor_include_luma", False)),
                )

                if bool(self.config.get("crypto.chroma_anchor_include_dec", True)):
                    dec_chroma_mask = mask_dec_supervise if mask_dec_supervise is not None else mask_target_supervise
                    loss_dec_chroma_anchor, metric_dec_chroma_gap, _ = self._chroma_anchor_loss_bhwc(
                        img_A_hat,
                        img_A,
                        dec_chroma_mask,
                        include_luma=bool(self.config.get("crypto.dec_chroma_anchor_include_luma", True)),
                        luma_margin=float(self.config.get("crypto.dec_chroma_anchor_luma_margin", 0.025)),
                    )

                if img_wrong is not None and bool(self.config.get("crypto.chroma_anchor_include_wrong", True)):
                    wrong_chroma_mask = mask_wrong_supervise if mask_wrong_supervise is not None else mask_target_supervise
                    wrong_chroma_to_c = bool(
                        self.config.get("crypto.wrong_chroma_anchor_to_c", not strict_route_split)
                    )
                    wrong_chroma_ref = img_C_final.detach() if bool(
                        wrong_chroma_to_c
                    ) else img_A
                    loss_wrong_chroma_anchor, metric_wrong_chroma_gap, _ = self._chroma_anchor_loss_bhwc(
                        img_wrong,
                        wrong_chroma_ref,
                        wrong_chroma_mask,
                        include_luma=bool(self.config.get("crypto.wrong_chroma_anchor_include_luma", False)),
                    )


            if bool(self.config.get("crypto.enable_color_outlier_guard", False)):
                color_mask = face_mask_reg if face_mask_reg is not None else mask_target_supervise
                loss_color_enc, metric_color_outlier_gap = self._color_outlier_loss_bhwc(
                    img_C_artifact_route,
                    img_A,
                    color_mask,
                )
                loss_color_outlier = loss_color_enc

                if bool(self.config.get("crypto.color_outlier_include_dec", True)):
                    dec_color_mask = mask_dec_supervise if mask_dec_supervise is not None else color_mask
                    loss_color_dec, _ = self._color_outlier_loss_bhwc(
                        img_A_hat,
                        img_A,
                        dec_color_mask,
                        luma_margin=float(self.config.get("crypto.dec_color_outlier_luma_margin", 0.040)),
                        chroma_margin=float(self.config.get("crypto.dec_color_outlier_chroma_margin", 0.014)),
                    )
                    dec_color_scale = max(float(self.config.get("crypto.color_outlier_dec_scale", 0.80)), 0.0)
                    loss_color_outlier = loss_color_outlier + dec_color_scale * loss_color_dec

                if img_wrong is not None and bool(self.config.get("crypto.color_outlier_include_wrong", True)):
                    wrong_color_mask = mask_wrong_supervise if mask_wrong_supervise is not None else color_mask
                    wrong_color_ref = img_C_final.detach() if bool(
                        self.config.get("crypto.color_outlier_wrong_ref_c", False)
                    ) else img_A
                    loss_color_wrong, _ = self._color_outlier_loss_bhwc(
                        img_wrong,
                        wrong_color_ref,
                        wrong_color_mask,
                        luma_margin=float(self.config.get("crypto.wrong_color_outlier_luma_margin", 0.055)),
                        chroma_margin=float(self.config.get("crypto.wrong_color_outlier_chroma_margin", 0.020)),
                    )
                    wrong_color_scale = max(float(self.config.get("crypto.color_outlier_wrong_scale", 0.45)), 0.0)
                    loss_color_outlier = loss_color_outlier + wrong_color_scale * loss_color_wrong

                if bool(self.config.get("crypto.color_outlier_include_eye", True)) and eye_focus_mask is not None:
                    loss_color_eye, _ = self._color_outlier_loss_bhwc(
                        img_C_nat,
                        img_A,
                        eye_focus_mask,
                        luma_margin=float(self.config.get("crypto.eye_color_outlier_luma_margin", 0.035)),
                        chroma_margin=float(self.config.get("crypto.eye_color_outlier_chroma_margin", 0.014)),
                    )
                    eye_color_scale = max(float(self.config.get("crypto.color_outlier_eye_scale", 0.70)), 0.0)
                    loss_color_outlier = loss_color_outlier + eye_color_scale * loss_color_eye

                if bool(self.config.get("crypto.color_outlier_include_oral", True)) and oral_focus_mask is not None:
                    loss_color_oral, _ = self._color_outlier_loss_bhwc(
                        img_C_nat,
                        img_A,
                        oral_focus_mask,
                        luma_margin=float(self.config.get("crypto.oral_color_outlier_luma_margin", 0.040)),
                        chroma_margin=float(self.config.get("crypto.oral_color_outlier_chroma_margin", 0.016)),
                    )
                    oral_color_scale = max(float(self.config.get("crypto.color_outlier_oral_scale", 0.50)), 0.0)
                    loss_color_outlier = loss_color_outlier + oral_color_scale * loss_color_oral


            if bool(self.config.get("crypto.enable_patch_artifact_guard", False)):
                patch_mask = face_mask_reg if face_mask_reg is not None else mask_target_supervise
                patch_erode_k = int(self.config.get("crypto.patch_guard_erode_k", 1))
                patch_mask = self._erode_mask(patch_mask, patch_erode_k)
                loss_patch_enc, metric_patch_luma_gap, metric_patch_grad_gap = self._patch_artifact_loss_bhwc(
                    img_C_artifact_route,
                    img_A,
                    patch_mask,
                )
                loss_patch_artifact = loss_patch_enc

                if bool(self.config.get("crypto.patch_guard_include_dec", True)):
                    dec_patch_mask = mask_dec_supervise if mask_dec_supervise is not None else patch_mask
                    dec_patch_scale = max(float(self.config.get("crypto.patch_guard_dec_scale", 0.35)), 0.0)
                    loss_patch_dec, _, _ = self._patch_artifact_loss_bhwc(
                        img_A_hat,
                        img_A,
                        dec_patch_mask,
                        luma_margin=float(self.config.get("crypto.dec_patch_guard_luma_margin", 0.060)),
                        residual_grad_margin=float(self.config.get("crypto.dec_patch_guard_residual_grad_margin", 0.005)),
                        grad_margin=float(self.config.get("crypto.dec_patch_guard_grad_margin", 0.008)),
                    )
                    loss_patch_artifact = loss_patch_artifact + dec_patch_scale * loss_patch_dec

                if img_wrong is not None and bool(self.config.get("crypto.patch_guard_include_wrong", True)):
                    wrong_patch_mask = mask_wrong_supervise if mask_wrong_supervise is not None else patch_mask
                    wrong_patch_scale = max(float(self.config.get("crypto.patch_guard_wrong_scale", 0.55)), 0.0)
                    loss_patch_wrong, _, _ = self._patch_artifact_loss_bhwc(
                        img_wrong,
                        img_A,
                        wrong_patch_mask,
                        luma_margin=float(self.config.get("crypto.wrong_patch_guard_luma_margin", 0.080)),
                        residual_grad_margin=float(self.config.get("crypto.wrong_patch_guard_residual_grad_margin", 0.007)),
                        grad_margin=float(self.config.get("crypto.wrong_patch_guard_grad_margin", 0.012)),
                    )
                    loss_patch_artifact = loss_patch_artifact + wrong_patch_scale * loss_patch_wrong


            if bool(self.config.get("crypto.enable_structural_artifact_guard", False)):
                struct_base_mask = mask_target_supervise if mask_target_supervise is not None else region_enc.get("core", None)
                struct_mask = struct_base_mask
                if bool(self.config.get("crypto.struct_guard_use_feature_mask", True)):
                    struct_feature_mask = self._build_feature_focus_mask(struct_base_mask)
                    if struct_feature_mask is not None:
                        struct_mask = struct_feature_mask
                    if eye_focus_mask is not None and bool(self.config.get("crypto.struct_guard_include_eye", True)):
                        struct_mask = _merge_masks(struct_mask, eye_focus_mask)
                    if oral_focus_mask is not None and bool(self.config.get("crypto.struct_guard_include_oral", True)):
                        struct_mask = _merge_masks(struct_mask, oral_focus_mask)
                    core_blend = float(self.config.get("crypto.struct_guard_core_blend", 0.20))
                    core_blend = min(max(core_blend, 0.0), 1.0)
                    if core_blend > 0.0:
                        struct_mask = _mix_masks(struct_mask, struct_base_mask, 1.0, core_blend)

                struct_erode_k = int(self.config.get("crypto.struct_guard_erode_k", 0))
                struct_mask = self._erode_mask(struct_mask, struct_erode_k)
                loss_struct_artifact, metric_struct_luma_gap, metric_struct_grad_gap, metric_struct_edge_gap = (
                    self._structural_artifact_loss_bhwc(
                        img_C_artifact_route,
                        img_A,
                        struct_mask,
                    )
                )


            if bool(self.config.get("crypto.enable_red_balance", False)):
                red_ref = img_A
                if teacher_ref is not None:
                    red_teacher_alpha = float(self.config.get("crypto.red_balance_ref_teacher_alpha", 0.0))
                    if bool(self.config.get("crypto.red_balance_use_teacher", False)):
                        red_teacher_alpha = max(red_teacher_alpha, 1.0)
                    red_teacher_alpha = min(max(red_teacher_alpha, 0.0), 1.0)
                    if red_teacher_alpha > 0.0:
                        if teacher_ref.shape[0] != img_A.shape[0]:
                            if teacher_ref.shape[0] == 1:
                                red_teacher = teacher_ref.expand(img_A.shape[0], -1, -1, -1)
                            else:
                                reps = (img_A.shape[0] // teacher_ref.shape[0]) + 1
                                red_teacher = teacher_ref.repeat(reps, 1, 1, 1)[:img_A.shape[0]]
                        else:
                            red_teacher = teacher_ref
                        red_ref = (1.0 - red_teacher_alpha) * img_A + red_teacher_alpha * red_teacher

                red_mask_enc = face_mask_reg if face_mask_reg is not None else mask_target_supervise
                red_mask_dec = mask_dec_supervise if mask_dec_supervise is not None else mask_target_supervise
                red_mask_wrong = mask_wrong_supervise if mask_wrong_supervise is not None else mask_target_supervise

                loss_red_enc, metric_red_rg_enc, metric_red_rb_enc = self._red_cast_balance_loss_bhwc(
                    img_C_artifact_route,
                    red_ref,
                    red_mask_enc,
                )
                loss_red_balance = loss_red_enc
                metric_red_rg = metric_red_rg_enc
                metric_red_rb = metric_red_rb_enc

                if bool(self.config.get("crypto.red_balance_include_dec", True)):
                    red_dec_scale = max(float(self.config.get("crypto.red_balance_dec_scale", 0.80)), 0.0)
                    loss_red_dec, metric_red_rg_dec, metric_red_rb_dec = self._red_cast_balance_loss_bhwc(
                        img_A_hat,
                        img_A,
                        red_mask_dec,
                    )
                    loss_red_balance = loss_red_balance + red_dec_scale * loss_red_dec
                    metric_red_rg = 0.5 * (metric_red_rg + metric_red_rg_dec)
                    metric_red_rb = 0.5 * (metric_red_rb + metric_red_rb_dec)

                if img_wrong is not None and bool(self.config.get("crypto.red_balance_include_wrong", True)):
                    red_wrong_scale = max(float(self.config.get("crypto.red_balance_wrong_scale", 0.60)), 0.0)
                    loss_red_wrong, metric_red_rg_wrong, metric_red_rb_wrong = self._red_cast_balance_loss_bhwc(
                        img_wrong,
                        img_A,
                        red_mask_wrong,
                    )
                    loss_red_balance = loss_red_balance + red_wrong_scale * loss_red_wrong
                    metric_red_rg = 0.5 * (metric_red_rg + metric_red_rg_wrong)
                    metric_red_rb = 0.5 * (metric_red_rb + metric_red_rb_wrong)


            if bool(self.config.get("crypto.enable_highlight_guard", False)):
                highlight_ref = img_A
                if teacher_ref is not None:
                    teacher_alpha = float(self.config.get("crypto.highlight_ref_teacher_alpha", 0.0))
                    teacher_alpha = min(max(teacher_alpha, 0.0), 1.0)
                    if teacher_alpha > 0.0:
                        if teacher_ref.shape[0] != img_A.shape[0]:
                            if teacher_ref.shape[0] == 1:
                                highlight_teacher = teacher_ref.expand(img_A.shape[0], -1, -1, -1)
                            else:
                                reps = (img_A.shape[0] // teacher_ref.shape[0]) + 1
                                highlight_teacher = teacher_ref.repeat(reps, 1, 1, 1)[:img_A.shape[0]]
                        else:
                            highlight_teacher = teacher_ref
                        highlight_ref = (1.0 - teacher_alpha) * img_A + teacher_alpha * highlight_teacher

                highlight_mask = face_mask_reg if face_mask_reg is not None else mask_target_supervise
                loss_highlight, metric_highlight_peak, metric_highlight_coverage = self._highlight_guard_loss_bhwc(
                    img_C_artifact_route,
                    highlight_ref,
                    highlight_mask,
                    hard_thr=self.config.get("crypto.highlight_hard_thr", 0.88),
                    use_ref=self.config.get("crypto.highlight_use_ref", False),
                    ref_margin=self.config.get("crypto.highlight_ref_margin", 0.035),
                )

                if bool(self.config.get("crypto.enable_dec_highlight_guard", True)):
                    dec_highlight_mask = mask_dec_supervise if mask_dec_supervise is not None else highlight_mask
                    if bool(self.config.get("crypto.dec_highlight_use_face_mask", True)):
                        dec_highlight_mask = _merge_masks(dec_highlight_mask, highlight_mask)
                    loss_dec_highlight, metric_dec_highlight_peak, metric_dec_highlight_coverage = (
                        self._highlight_guard_loss_bhwc(
                            img_A_hat,
                            img_A,
                            dec_highlight_mask,
                            hard_thr=self.config.get(
                                "crypto.dec_highlight_hard_thr",
                                self.config.get("crypto.highlight_hard_thr", 0.88),
                            ),
                            use_ref=self.config.get("crypto.dec_highlight_use_ref", False),
                            ref_margin=self.config.get(
                                "crypto.dec_highlight_ref_margin",
                                self.config.get("crypto.highlight_ref_margin", 0.035),
                            ),
                        )
                    )

                if img_wrong is not None and bool(self.config.get("crypto.enable_wrong_highlight_guard", True)):
                    wrong_highlight_mask = mask_wrong_supervise if mask_wrong_supervise is not None else highlight_mask
                    if bool(self.config.get("crypto.wrong_highlight_use_face_mask", True)):
                        wrong_highlight_mask = _merge_masks(wrong_highlight_mask, highlight_mask)
                    loss_wrong_highlight, metric_wrong_highlight_peak, metric_wrong_highlight_coverage = (
                        self._highlight_guard_loss_bhwc(
                            img_wrong,
                            img_A,
                            wrong_highlight_mask,
                            hard_thr=self.config.get(
                                "crypto.wrong_highlight_hard_thr",
                                self.config.get("crypto.dec_highlight_hard_thr", self.config.get("crypto.highlight_hard_thr", 0.88)),
                            ),
                            use_ref=self.config.get("crypto.wrong_highlight_use_ref", False),
                            ref_margin=self.config.get(
                                "crypto.wrong_highlight_ref_margin",
                                self.config.get("crypto.dec_highlight_ref_margin", self.config.get("crypto.highlight_ref_margin", 0.035)),
                            ),
                        )
                    )


            if strict_route_split and bool(self.config.get("crypto.enable_id_clean_guard", False)):
                id_clean_mask = face_mask_reg if face_mask_reg is not None else mask_target_supervise
                if id_clean_mask is None:
                    id_clean_mask = mask_C_id
                id_clean_erode_k = int(self.config.get("crypto.id_clean_guard_erode_k", 1))
                id_clean_mask = self._erode_mask(id_clean_mask, id_clean_erode_k)

                if id_clean_mask is not None:
                    loss_id_patch, id_patch_luma, id_patch_grad = self._patch_artifact_loss_bhwc(
                        img_C_id_path,
                        img_A,
                        id_clean_mask,
                        luma_margin=float(self.config.get("crypto.id_clean_patch_luma_margin", 0.085)),
                        residual_grad_margin=float(self.config.get("crypto.id_clean_patch_residual_grad_margin", 0.007)),
                        grad_margin=float(self.config.get("crypto.id_clean_patch_grad_margin", 0.014)),
                    )

                    id_struct_mask = id_clean_mask
                    if bool(self.config.get("crypto.id_clean_use_feature_mask", True)):
                        id_feature_mask = self._build_feature_focus_mask(id_clean_mask)
                        if id_feature_mask is not None:
                            id_core_blend = float(self.config.get("crypto.id_clean_feature_core_blend", 0.28))
                            id_core_blend = min(max(id_core_blend, 0.0), 1.0)
                            id_struct_mask = _mix_masks(id_feature_mask, id_clean_mask, 1.0, id_core_blend)

                    loss_id_struct, id_struct_luma, id_struct_grad, id_struct_edge = (
                        self._structural_artifact_loss_bhwc(
                            img_C_id_path,
                            img_A,
                            id_struct_mask,
                            luma_margin=float(self.config.get("crypto.id_clean_struct_luma_margin", 0.070)),
                            grad_margin=float(self.config.get("crypto.id_clean_struct_grad_margin", 0.014)),
                            edge_margin=float(self.config.get("crypto.id_clean_struct_edge_margin", 0.008)),
                        )
                    )

                    loss_id_color, id_color_gap = self._color_outlier_loss_bhwc(
                        img_C_id_path,
                        img_A,
                        id_clean_mask,
                        luma_margin=float(self.config.get("crypto.id_clean_color_luma_margin", 0.080)),
                        chroma_margin=float(self.config.get("crypto.id_clean_color_chroma_margin", 0.022)),
                    )
                    loss_id_hl, id_hl_peak, _ = self._highlight_guard_loss_bhwc(
                        img_C_id_path,
                        img_A,
                        id_clean_mask,
                        hard_thr=self.config.get(
                            "crypto.id_clean_highlight_hard_thr",
                            self.config.get("crypto.highlight_hard_thr", 0.88),
                        ),
                        use_ref=self.config.get("crypto.id_clean_highlight_use_ref", False),
                        ref_margin=self.config.get("crypto.id_clean_highlight_ref_margin", 0.045),
                    )

                    id_patch_scale = max(float(self.config.get("crypto.id_clean_patch_scale", 0.65)), 0.0)
                    id_struct_scale = max(float(self.config.get("crypto.id_clean_struct_scale", 0.75)), 0.0)
                    id_color_scale = max(float(self.config.get("crypto.id_clean_color_scale", 0.35)), 0.0)
                    id_hl_scale = max(float(self.config.get("crypto.id_clean_highlight_scale", 0.22)), 0.0)
                    loss_id_clean_guard = (
                        id_patch_scale * loss_id_patch
                        + id_struct_scale * loss_id_struct
                        + id_color_scale * loss_id_color
                        + id_hl_scale * loss_id_hl
                    )

                    metric_id_clean_luma_gap = torch.maximum(id_patch_luma, id_struct_luma).detach()
                    metric_id_clean_struct_gap = torch.maximum(
                        id_patch_grad,
                        torch.maximum(id_struct_grad, id_struct_edge),
                    ).detach()
                    metric_id_clean_color_gap = id_color_gap.detach()
                    metric_id_clean_highlight_peak = id_hl_peak.detach()


            if bool(self.config.get("crypto.enable_eye_compensation", False)) and eye_focus_mask is not None:
                eye_ref = img_A
                if (not disable_teacher_color_terms) or bool(
                    self.config.get("crypto.region_teacher_luma_when_color_disabled", False)
                ):
                    eye_ref = teacher_ref if (teacher_ref is not None and bool(self.config.get("crypto.eye_comp_use_teacher", True))) else img_A
                if eye_ref is not None:
                    if eye_ref.shape[0] != img_C_nat.shape[0]:
                        if eye_ref.shape[0] == 1:
                            eye_ref = eye_ref.expand(img_C_nat.shape[0], -1, -1, -1)
                        else:
                            reps = (img_C_nat.shape[0] // eye_ref.shape[0]) + 1
                            eye_ref = eye_ref.repeat(reps, 1, 1, 1)[:img_C_nat.shape[0]]

                    pred_ycc = self._bgr_to_ycbcr_bhwc(img_C_nat)
                    ref_ycc = self._bgr_to_ycbcr_bhwc(eye_ref)
                    pred_y = pred_ycc[..., 0]
                    ref_y = ref_ycc[..., 0]
                    eye_m = torch.clamp(eye_focus_mask.float(), min=0.0, max=1.0)
                    eye_denom = torch.clamp(eye_m.mean(), min=1e-6)
                    metric_eye_cov = eye_m.mean().detach()

                    metric_eye_luma_gap = (torch.abs(pred_y - ref_y) * eye_m).mean() / eye_denom
                    metric_eye_dark_gap = (torch.clamp(ref_y - pred_y, min=0.0) * eye_m).mean() / eye_denom
                    metric_eye_blue_gap = (
                        (
                            torch.abs(pred_ycc[..., 1] - ref_ycc[..., 1])
                            + torch.abs(pred_ycc[..., 2] - ref_ycc[..., 2])
                        )
                        * eye_m
                    ).mean() / eye_denom
                    if bool(self.config.get("crypto.eye_shortcut_gate_enable", False)):
                        dark_low = float(self.config.get("crypto.eye_shortcut_dark_low", 0.020))
                        dark_high = float(self.config.get("crypto.eye_shortcut_dark_high", 0.075))
                        if dark_high <= dark_low:
                            dark_high = dark_low + 1e-6
                        blue_low = float(self.config.get("crypto.eye_shortcut_blue_low", 0.012))
                        blue_high = float(self.config.get("crypto.eye_shortcut_blue_high", 0.045))
                        if blue_high <= blue_low:
                            blue_high = blue_low + 1e-6
                        eye_dark_pressure = torch.clamp(
                            (metric_eye_dark_gap.detach() - dark_low) / (dark_high - dark_low),
                            min=0.0,
                            max=1.0,
                        )
                        eye_blue_pressure = torch.clamp(
                            (metric_eye_blue_gap.detach() - blue_low) / (blue_high - blue_low),
                            min=0.0,
                            max=1.0,
                        )
                        metric_eye_shortcut_pressure = torch.maximum(eye_dark_pressure, eye_blue_pressure)
                        eye_gate_floor = min(
                            max(float(self.config.get("crypto.eye_shortcut_gate_floor", 0.08)), 0.0),
                            1.0,
                        )
                        metric_eye_shortcut_gate = torch.clamp(
                            eye_gate_floor + (1.0 - eye_gate_floor) * (1.0 - metric_eye_shortcut_pressure),
                            min=eye_gate_floor,
                            max=1.0,
                        )
                    eye_luma_margin = float(self.config.get("crypto.eye_luma_margin", 0.010))
                    if eye_luma_margin > 0.0:
                        loss_eye_luma = torch.clamp(metric_eye_luma_gap - eye_luma_margin, min=0.0)
                    else:
                        loss_eye_luma = metric_eye_luma_gap

                    eye_spec_thr = float(self.config.get("crypto.eye_spec_thr", 0.82))
                    pred_hi = torch.clamp(pred_y - eye_spec_thr, min=0.0)
                    ref_hi = torch.clamp(ref_y - eye_spec_thr, min=0.0)
                    metric_eye_spec_peak = (pred_hi * eye_m).mean() / eye_denom
                    loss_eye_spec = (torch.abs(pred_hi - ref_hi) * eye_m).mean() / eye_denom

                    loss_eye_smooth = self._grad_match_loss_bhwc(img_C_nat, eye_ref, eye_focus_mask)


            if s4_enable and bool(self.config.get("crypto.enable_oral_compensation", False)) and oral_focus_mask is not None:
                oral_ref = img_A
                if (not disable_teacher_color_terms) or bool(
                    self.config.get("crypto.region_teacher_luma_when_color_disabled", False)
                ):
                    oral_ref = teacher_ref if (teacher_ref is not None and bool(self.config.get("crypto.oral_comp_use_teacher", True))) else img_A
                if oral_ref is not None:
                    if oral_ref.shape[0] != img_C_nat.shape[0]:
                        if oral_ref.shape[0] == 1:
                            oral_ref = oral_ref.expand(img_C_nat.shape[0], -1, -1, -1)
                        else:
                            reps = (img_C_nat.shape[0] // oral_ref.shape[0]) + 1
                            oral_ref = oral_ref.repeat(reps, 1, 1, 1)[:img_C_nat.shape[0]]

                    pred_y = self._bgr_to_ycbcr_bhwc(img_C_nat)[..., 0]
                    ref_y = self._bgr_to_ycbcr_bhwc(oral_ref)[..., 0]
                    oral_m = torch.clamp(oral_focus_mask.float(), min=0.0, max=1.0)
                    oral_denom = torch.clamp(oral_m.mean(), min=1e-6)
                    metric_oral_cov = oral_m.mean().detach()

                    metric_oral_luma_gap = (torch.abs(pred_y - ref_y) * oral_m).mean() / oral_denom
                    oral_luma_margin = float(self.config.get("crypto.oral_luma_margin", 0.010))
                    if oral_luma_margin > 0.0:
                        loss_oral_luma = torch.clamp(metric_oral_luma_gap - oral_luma_margin, min=0.0)
                    else:
                        loss_oral_luma = metric_oral_luma_gap

                    oral_spec_thr = float(self.config.get("crypto.oral_spec_thr", 0.80))
                    pred_hi = torch.clamp(pred_y - oral_spec_thr, min=0.0)
                    ref_hi = torch.clamp(ref_y - oral_spec_thr, min=0.0)
                    metric_oral_spec_peak = (pred_hi * oral_m).mean() / oral_denom
                    loss_oral_spec = (torch.abs(pred_hi - ref_hi) * oral_m).mean() / oral_denom

                    loss_oral_smooth = self._grad_match_loss_bhwc(img_C_nat, oral_ref, oral_focus_mask)
                    oral_dark_margin = float(self.config.get("crypto.oral_dark_margin", 0.045))
                    loss_oral_darkshift = self._dark_shift_penalty_bhwc(
                        img_C_nat, oral_ref, oral_focus_mask, margin=oral_dark_margin
                    )


            nonface_mask = None
            if bool(self.config.get("crypto.use_region_nonface_consistency", True)) and region_enc is not None:
                nonface_mask = region_enc.get("nonface", None)
            use_raw_headmask_nonface = bool(self.config.get("crypto.nonface_consistency_use_raw_headmask", True))
            if use_raw_headmask_nonface and nonface_mask is None:
                raw_face_mask_for_nonface = enc_out.get("raster_headmask", None)
                if raw_face_mask_for_nonface is None:
                    raw_face_mask_for_nonface = self.mask.get("head", None)
                if raw_face_mask_for_nonface is not None:
                    raw_face_mask_for_nonface = torch.clamp(raw_face_mask_for_nonface.float(), min=0.0, max=1.0)
                    full_fg = full_fg_global if exclude_hair_loss else enc_out.get("fullmask", None)
                    if full_fg is not None:
                        nonface_mask = torch.clamp(
                            full_fg.float() * (1.0 - raw_face_mask_for_nonface),
                            min=0.0,
                            max=1.0,
                        )
                    else:
                        nonface_mask = torch.clamp(1.0 - raw_face_mask_for_nonface, min=0.0, max=1.0)
            if nonface_mask is None:
                nonface_mask = enc_out.get("passthrough_nonface_mask", None)
            use_nonface_raw = bool(self.config.get("crypto.nonface_consistency_use_raw", True))
            nonface_pred = img_C_fuse_raw if use_nonface_raw else img_C_fuse
            if nonface_mask is None:
                face_mask_for_nonface = enc_out.get("passthrough_face_mask", None)
                if face_mask_for_nonface is None:
                    face_mask_for_nonface = region_enc.get("face_soft", None)
                full_fg = full_fg_global if exclude_hair_loss else enc_out.get("fullmask", None)
                if face_mask_for_nonface is not None:
                    if full_fg is not None:
                        nonface_mask = torch.clamp(full_fg.float() * (1.0 - face_mask_for_nonface.float()), min=0.0, max=1.0)
                    else:
                        nonface_mask = torch.clamp(1.0 - face_mask_for_nonface.float(), min=0.0, max=1.0)

            if nonface_mask is not None:
                nonface_erode_k = int(self.config.get("crypto.nonface_consistency_erode_k", 1))
                nonface_mask = self._erode_mask(nonface_mask, nonface_erode_k)
                if (
                    nonface_mask is not None
                    and eye_focus_mask is not None
                    and bool(self.config.get("crypto.nonface_exclude_eye_region", False))
                ):
                    eye_excl_scale = float(self.config.get("crypto.nonface_eye_exclude_scale", 1.0))
                    eye_excl_scale = min(max(eye_excl_scale, 0.0), 2.0)
                    nonface_mask = torch.clamp(nonface_mask - eye_excl_scale * eye_focus_mask.float(), min=0.0, max=1.0)
                if (
                    nonface_mask is not None
                    and oral_focus_mask is not None
                    and bool(self.config.get("crypto.nonface_exclude_oral_region", False))
                ):
                    oral_excl_scale = float(self.config.get("crypto.nonface_oral_exclude_scale", 1.0))
                    oral_excl_scale = min(max(oral_excl_scale, 0.0), 2.0)
                    nonface_mask = torch.clamp(nonface_mask - oral_excl_scale * oral_focus_mask.float(), min=0.0, max=1.0)
                if nonface_mask is not None:
                    nonface_m3 = nonface_mask.unsqueeze(-1).expand(-1, -1, -1, 3)
                    nonface_denom = torch.clamp(nonface_m3.mean(), min=1e-6)
                    metric_nonface_l1 = torch.abs(nonface_pred - img_A).mul(nonface_m3).mean() / nonface_denom
                    nonface_margin = float(self.config.get("crypto.nonface_consistency_margin", 0.02))
                    if nonface_margin > 0:
                        loss_nonface_consistency = torch.clamp(metric_nonface_l1 - nonface_margin, min=0.0)
                    else:
                        loss_nonface_consistency = metric_nonface_l1


            if bool(self.config.get("crypto.adaptive_nonface_guard", False)):
                nonface_guard_thr = float(self.config.get("crypto.adaptive_nonface_guard_thr", 0.34))
                nonface_guard_slope = float(self.config.get("crypto.adaptive_nonface_guard_slope", 2.0))
                nonface_guard_min = float(self.config.get("crypto.adaptive_nonface_guard_min", 0.65))
                nonface_excess = torch.clamp(metric_nonface_l1.detach() - nonface_guard_thr, min=0.0)
                metric_nonface_guard = torch.clamp(
                    1.0 - nonface_guard_slope * nonface_excess,
                    min=nonface_guard_min,
                    max=1.0,
                )


            grad_ref = (
                teacher_ref
                if (teacher_ref is not None and bool(self.config.get("crypto.grad_use_teacher_ref", True)))
                else img_A
            )
            grad_ref_lowpass_k = int(self.config.get("crypto.grad_ref_lowpass_k", 0))
            grad_pred = img_C_nat
            if grad_ref_lowpass_k > 1:
                k = grad_ref_lowpass_k if grad_ref_lowpass_k % 2 == 1 else grad_ref_lowpass_k + 1
                grad_ref = gaussian_blur2d(grad_ref.permute(0, 3, 1, 2), (k, k), (1.0, 1.0)).permute(0, 2, 3, 1)
                grad_pred = gaussian_blur2d(grad_pred.permute(0, 3, 1, 2), (k, k), (1.0, 1.0)).permute(0, 2, 3, 1)
            loss_grad = self._grad_match_loss_bhwc(grad_pred, grad_ref, face_mask_reg)


            img_C_range = img_C_range_route
            range_mask = enc_out.get("raster_headmask", None) if exclude_hair_loss else enc_out.get("fullmask", None)
            if strict_route_split:
                range_mask = mask_natural_reg
            if (not strict_route_split) and (strict_face_only or self.config.get("crypto.reduce_nonface_interference", False)):
                img_C_range = img_C
                range_mask = mask_natural_reg
            elif b2_enable:


                range_mask = mask_natural_reg
            else:
                if range_mask is None:
                    if enc_out.get("raster_headmask", None) is not None:
                        range_mask = enc_out.get("raster_headmask")
                    elif "head" in self.mask:
                        range_mask = self.mask["head"]
            range_erosion_k = mask_erosion_k
            if self.config.get("pipe.use_hair", False):
                max_range_erode = int(self.config.get("crypto.max_range_erosion_when_hair", 2))
                range_erosion_k = min(range_erosion_k, max_range_erode)
            range_mask = self._erode_mask(range_mask, range_erosion_k)
            loss_enc_range = self._range_penalty_bhwc(img_C_range, range_mask)
            loss_spot = self._spot_penalty_bhwc(img_C_range, range_mask)
            spot_ref_dark_w = float(self.config.get("crypto.spot_ref_dark_weight", 0.0))
            if spot_ref_dark_w > 0.0:
                spot_ref = teacher_ref if teacher_ref is not None else img_A
                spot_ref_margin = float(self.config.get("crypto.spot_ref_dark_margin", 0.06))
                loss_spot = loss_spot + spot_ref_dark_w * self._dark_shift_penalty_bhwc(
                    img_C_range, spot_ref, range_mask, spot_ref_margin
                )
            if b2_enable and b2_dark_shift_scale > 0.0:
                dark_ref = teacher_ref if teacher_ref is not None else img_A
                loss_spot = loss_spot + b2_dark_shift_scale * self._dark_shift_penalty_bhwc(
                    img_C_nat, dark_ref, mask_natural_reg, margin=b2_dark_margin
                )


            src_l1_margin = float(self.config.get("crypto.src_l1_margin", 0.0))
            if src_l1_margin > 0:
                src_mask = None
                src_mask = region_enc.get("core", None)
                src_mask = self._erode_mask(src_mask, mask_erosion_k)
                if src_mask is not None:
                    src_mask = src_mask.unsqueeze(-1).expand(-1, -1, -1, 3)
                    metric_src_l1 = torch.nn.functional.l1_loss(img_C * src_mask, img_A * src_mask)
                else:
                    metric_src_l1 = torch.nn.functional.l1_loss(img_C, img_A)
                loss_src_l1_away = torch.clamp(src_l1_margin - metric_src_l1, min=0.0)


            if bool(self.config.get("crypto.enable_geo_crypto", False)):
                if enc_out.get("geo_shift", None) is not None:
                    metric_geo_shift_enc = enc_out["geo_shift"]
                    if enc_out.get("flame_warp_shift", None) is not None:
                        metric_flame_warp_shift = enc_out["flame_warp_shift"]
                    geo_enc_min = float(self.config.get("crypto.geo_enc_min", 0.0))
                    geo_enc_max = float(self.config.get("crypto.geo_enc_max", 0.0))


                    geo_leak_th = self.config.get("crypto.geo_leak_sim_th", None)
                    geo_leak_min = float(self.config.get("crypto.geo_leak_min", 0.0))
                    if geo_leak_th is not None and geo_leak_min > 0:
                        try:
                            if float(sim_A_C.detach().item()) > float(geo_leak_th):
                                geo_enc_min = max(geo_enc_min, geo_leak_min)
                        except Exception:
                            pass
                    if geo_enc_min > 0:
                        loss_geo_enc = loss_geo_enc + torch.clamp(geo_enc_min - metric_geo_shift_enc, min=0.0)
                    if geo_enc_max > 0:
                        loss_geo_enc = loss_geo_enc + torch.clamp(metric_geo_shift_enc - geo_enc_max, min=0.0)
                    geo_loss_scale = float(self.config.get("crypto.geo_loss_scale", 1.0))
                    if geo_loss_scale != 1.0:
                        loss_geo_enc = loss_geo_enc * geo_loss_scale

                if dec_out.get("geo_dec_residual", None) is not None:
                    loss_geo_dec = dec_out["geo_dec_residual"]

                if wrong_out is not None:
                    if wrong_out.get("geo_shift", None) is not None:
                        metric_geo_shift_wrong = wrong_out["geo_shift"]
                    if wrong_out.get("geo_dec_residual", None) is not None:
                        geo_wrong_margin = float(self.config.get("crypto.geo_wrong_min", 0.0))
                        if geo_wrong_margin > 0:
                            loss_geo_wrong = torch.clamp(geo_wrong_margin - wrong_out["geo_dec_residual"], min=0.0)


            if bool(self.config.get("crypto.feature_structure_enable", False)):
                verts_C = enc_out.get("head_verts_refine", None)
                verts_A = dec_out.get("head_verts_refine", None)
                if verts_C is not None and verts_A is not None:
                    feat_C, outline_C = self._feature_structure_vector(verts_C)
                    feat_A, outline_A = self._feature_structure_vector(verts_A.detach())
                    verts_B = self._target_structure_vertices(verts_C.shape[0], verts_C.device, verts_C.dtype)
                    feat_B, outline_B = self._feature_structure_vector(verts_B) if verts_B is not None else (None, None)
                    if feat_C is not None and feat_A is not None:
                        start = int(self.config.get("crypto.feature_structure_start_step", 1800))
                        ramp = max(int(self.config.get("crypto.feature_structure_ramp_steps", 1600)), 1)
                        if self.global_step >= start:
                            phase = min(max(float(self.global_step - start) / float(ramp), 0.0), 1.0)
                        else:
                            phase = 0.0
                        ahat_gate = torch.tensor(1.0, device=verts_C.device, dtype=verts_C.dtype)
                        if bool(self.config.get("crypto.feature_structure_ahat_gate", True)):
                            ahat_min = float(self.config.get("crypto.feature_structure_ahat_min", 0.82))
                            ahat_full = float(self.config.get("crypto.feature_structure_ahat_full", 0.90))
                            ahat_gate = torch.clamp(
                                (sim_A_Ahat.detach().to(device=verts_C.device, dtype=verts_C.dtype) - ahat_min)
                                / max(ahat_full - ahat_min, 1.0e-6),
                                min=0.0,
                                max=1.0,
                            )
                        metric_feature_structure_gate = torch.as_tensor(
                            phase,
                            device=verts_C.device,
                            dtype=verts_C.dtype,
                        ) * ahat_gate

                        ca_gap = torch.mean(torch.abs(feat_C - feat_A), dim=-1)
                        metric_feature_structure_ca = torch.mean(ca_gap.detach())
                        if feat_B is not None:
                            feat_B = feat_B.detach()
                            target_alpha = float(self.config.get("crypto.feature_structure_target_alpha", 0.55))
                            target_alpha = min(max(target_alpha, 0.0), 1.0)
                            feat_target = feat_A + target_alpha * (feat_B - feat_A)
                            metric_feature_structure_cb = torch.mean(torch.abs(feat_C.detach() - feat_B), dim=-1).mean()
                            loss_feature_structure_target = torch.mean(torch.abs(feat_C - feat_target.detach()))

                            target_move = torch.mean(torch.abs(feat_target.detach() - feat_A), dim=-1)
                            move_ratio = float(self.config.get("crypto.feature_structure_move_ratio", 0.30))
                            move_min = float(self.config.get("crypto.feature_structure_move_min", 0.006))
                            move_max = float(self.config.get("crypto.feature_structure_move_max", 0.035))
                            move_margin = torch.clamp(target_move * move_ratio, min=move_min, max=move_max)
                        else:
                            metric_feature_structure_cb = torch.tensor(0.0, device=verts_C.device, dtype=verts_C.dtype)
                            move_margin = torch.full_like(
                                ca_gap,
                                float(self.config.get("crypto.feature_structure_move_min", 0.006)),
                            )
                        loss_feature_structure_move = torch.mean(torch.clamp(move_margin.detach() - ca_gap, min=0.0))

                        if outline_C is not None and outline_A is not None:
                            outline_ratio = outline_C / outline_A.detach().clamp_min(1.0e-6)
                            loss_feature_structure_outline = torch.mean(torch.abs(outline_ratio - 1.0))
                            metric_feature_structure_outline = torch.mean(torch.abs(outline_ratio.detach() - 1.0))

                        loss_feature_structure_target = loss_feature_structure_target * metric_feature_structure_gate
                        loss_feature_structure_move = loss_feature_structure_move * metric_feature_structure_gate
                        loss_feature_structure_outline = loss_feature_structure_outline * metric_feature_structure_gate


            if bool(self.config.get("crypto.flame_delta_structure_enable", False)):
                verts_C = enc_out.get("head_verts_refine", None)
                source_mode = str(self.config.get("crypto.flame_delta_structure_source", "source_flame")).lower()
                verts_A = None
                if source_mode in {"source_flame", "flame", "a_flame"}:
                    verts_A = enc_out.get("head_verts_flame", None)
                if verts_A is None:
                    verts_A = dec_out.get("head_verts_refine", None)
                if verts_C is not None and verts_A is not None:
                    feat_C = self._flame_delta_structure_vector(verts_C)
                    feat_A = self._flame_delta_structure_vector(verts_A.detach())
                    verts_B = self._target_structure_vertices(verts_C.shape[0], verts_C.device, verts_C.dtype)
                    feat_B = self._flame_delta_structure_vector(verts_B) if verts_B is not None else None
                    if feat_C is not None and feat_A is not None and feat_B is not None:
                        start = int(self.config.get("crypto.flame_delta_structure_start_step", 1800))
                        ramp = max(int(self.config.get("crypto.flame_delta_structure_ramp_steps", 1800)), 1)
                        if self.global_step >= start:
                            phase = min(max(float(self.global_step - start) / float(ramp), 0.0), 1.0)
                        else:
                            phase = 0.0
                        ahat_gate = torch.tensor(1.0, device=verts_C.device, dtype=verts_C.dtype)
                        if bool(self.config.get("crypto.flame_delta_structure_ahat_gate", True)):
                            ahat_min = float(self.config.get("crypto.flame_delta_structure_ahat_min", 0.84))
                            ahat_full = float(self.config.get("crypto.flame_delta_structure_ahat_full", 0.92))
                            ahat_gate = torch.clamp(
                                (sim_A_Ahat.detach().to(device=verts_C.device, dtype=verts_C.dtype) - ahat_min)
                                / max(ahat_full - ahat_min, 1.0e-6),
                                min=0.0,
                                max=1.0,
                            )
                        metric_flame_delta_gate = torch.as_tensor(
                            phase,
                            device=verts_C.device,
                            dtype=verts_C.dtype,
                        ) * ahat_gate

                        feat_A = feat_A.detach()
                        feat_B = feat_B.detach()
                        delta_ab = feat_B - feat_A
                        delta_ac = feat_C - feat_A
                        ab_mag = torch.linalg.norm(delta_ab, dim=-1).clamp_min(1.0e-6)
                        ac_mag = torch.linalg.norm(delta_ac, dim=-1)
                        metric_flame_delta_ca = ac_mag.detach().mean()
                        metric_flame_delta_cb = torch.linalg.norm(feat_C.detach() - feat_B, dim=-1).mean()
                        delta_dir = F.normalize(delta_ab, dim=-1, eps=1.0e-6)
                        ac_proj = torch.sum(delta_ac * delta_dir, dim=-1)
                        metric_flame_delta_ratio = (ac_proj.detach() / ab_mag.detach()).mean()
                        metric_flame_delta_cos = F.cosine_similarity(
                            delta_ac.detach(),
                            delta_ab.detach(),
                            dim=-1,
                            eps=1.0e-6,
                        ).mean()

                        ratio = float(self.config.get("crypto.flame_delta_structure_ratio", 0.42))
                        ratio = min(max(ratio, 0.0), 1.0)
                        target_feat = feat_A + ratio * delta_ab

                        cfg_weights = self.config.get("crypto.flame_delta_structure_feature_weights", None)
                        base_weights = [1.20, 1.15, 1.35, 1.25, 1.10, 1.15, 0.95, 1.15, 0.45, 0.35]
                        if isinstance(cfg_weights, (list, tuple)) and len(cfg_weights) == feat_C.shape[-1]:
                            weights = [float(v) for v in cfg_weights]
                        else:
                            weights = base_weights[: feat_C.shape[-1]]
                            if len(weights) < feat_C.shape[-1]:
                                weights.extend([1.0] * (feat_C.shape[-1] - len(weights)))
                        feature_w = torch.tensor(weights, device=verts_C.device, dtype=verts_C.dtype).view(1, -1)
                        component_scale = torch.clamp(
                            torch.abs(delta_ab.detach())
                            / max(float(self.config.get("crypto.flame_delta_structure_component_norm", 0.025)), 1.0e-6),
                            min=float(self.config.get("crypto.flame_delta_structure_weight_floor", 0.25)),
                            max=1.0,
                        )
                        feature_w = feature_w * component_scale
                        feature_w = feature_w / feature_w.mean(dim=-1, keepdim=True).clamp_min(1.0e-6)

                        loss_target = torch.mean(torch.abs(feat_C - target_feat) * feature_w)
                        min_ab = float(self.config.get("crypto.flame_delta_structure_min_ab", 0.0010))
                        valid = (ab_mag.detach() >= min_ab).to(dtype=verts_C.dtype)
                        valid_den = valid.sum().clamp_min(1.0)
                        proj_margin = ratio * ab_mag.detach()
                        loss_proj = (torch.clamp(proj_margin - ac_proj, min=0.0) * valid).sum() / valid_den
                        orth = delta_ac - ac_proj.unsqueeze(-1) * delta_dir
                        loss_orth = (torch.mean(torch.abs(orth) * feature_w, dim=-1) * valid).sum() / valid_den
                        loss_flame_delta_structure = (
                            loss_target
                            + float(self.config.get("crypto.flame_delta_structure_proj_weight", 0.60)) * loss_proj
                            + float(self.config.get("crypto.flame_delta_structure_orth_weight", 0.20)) * loss_orth
                        ) * metric_flame_delta_gate


            w_cycle = self.config.get("crypto.w_cycle", 10.0)
            w_pixel = self.config.get("crypto.w_pixel", 1.0)
            w_id = self.config.get("crypto.w_id", 0.5)
            w_away = self.config.get("crypto.w_away", 1.0)
            w_wrong = self.config.get("crypto.w_wrong", 1.0)
            w_lpips = self.config.get("crypto.w_lpips", 0.0)
            w_cycle_id = self.config.get("crypto.w_cycle_id", w_id)
            w_wrong_id = self.config.get("crypto.w_wrong_id", w_wrong)
            w_wrong_sim = self.config.get("crypto.w_wrong_sim", 0.0)
            w_wrong_anchor = self.config.get("crypto.w_wrong_anchor", 0.0)
            w_wrong_sep = self.config.get("crypto.w_wrong_sep", 2.0)
            w_wrong_feature_sep = self.config.get("crypto.w_wrong_feature_sep", 0.0)
            w_wrong_c_id = self.config.get("crypto.w_wrong_c_id", 0.0)
            w_wrong_natural = self.config.get("crypto.w_wrong_natural", 0.15)
            w_spot = self.config.get("crypto.w_spot", 0.0)
            w_anon_hard = self.config.get("crypto.w_anon_hard", 0.0)
            w_anon_floor = self.config.get("crypto.w_anon_floor", 0.0)
            w_ac_rebound = self.config.get("crypto.w_ac_rebound", 0.0)
            w_mid_id = self.config.get("crypto.w_mid_id", w_id)
            w_style = self.config.get("crypto.w_style", 0.0)
            w_feature_pixel = self.config.get("crypto.w_feature_pixel", 0.0)
            w_feature_lpips = self.config.get("crypto.w_feature_lpips", 0.0)
            w_region_id_carrier = self.config.get("crypto.w_region_id_carrier", 0.0)
            w_region_luma_stat = self.config.get("crypto.w_region_luma_stat", 0.0)
            w_region_grad_stat = self.config.get("crypto.w_region_grad_stat", 0.0)
            w_region_lowfreq = self.config.get("crypto.w_region_lowfreq", 0.0)
            w_region_source_floor = self.config.get("crypto.w_region_source_floor", 0.0)
            w_identity_direction = self.config.get("crypto.w_identity_direction", 0.0)
            w_visible_direction = self.config.get("crypto.w_visible_feature_direction", 0.0)
            w_eye_luma = self.config.get("crypto.w_eye_luma", 0.0)
            w_eye_spec = self.config.get("crypto.w_eye_spec", 0.0)
            w_eye_smooth = self.config.get("crypto.w_eye_smooth", 0.0)
            w_oral_luma = self.config.get("crypto.w_oral_luma", 0.0)
            w_oral_spec = self.config.get("crypto.w_oral_spec", 0.0)
            w_oral_smooth = self.config.get("crypto.w_oral_smooth", 0.0)
            w_oral_darkshift = self.config.get("crypto.w_oral_darkshift", 0.0)
            w_id_balance = self.config.get("crypto.w_id_balance", 0.0)
            w_skin_tone = self.config.get("crypto.w_skin_tone", 0.0)
            w_chroma_anchor = self.config.get("crypto.w_chroma_anchor", 0.35)
            w_dec_chroma_anchor = self.config.get("crypto.w_dec_chroma_anchor", 0.45)
            w_wrong_chroma_anchor = self.config.get("crypto.w_wrong_chroma_anchor", 0.25)
            w_red_balance = self.config.get("crypto.w_red_balance", 0.0)
            w_highlight = self.config.get("crypto.w_highlight", 0.0)
            w_dec_highlight = self.config.get("crypto.w_dec_highlight", 0.0)
            w_wrong_highlight = self.config.get("crypto.w_wrong_highlight", 0.0)
            w_color_outlier = self.config.get("crypto.w_color_outlier", 0.0)
            w_patch_artifact = self.config.get("crypto.w_patch_artifact", 0.0)
            w_struct_artifact = self.config.get("crypto.w_struct_artifact", 0.0)
            w_id_clean_guard = self.config.get("crypto.w_id_clean_guard", 0.0)
            w_wrong_to_c = self.config.get("crypto.w_wrong_to_c", 0.45)
            w_teacher_avoid = self.config.get("crypto.w_teacher_avoid", 0.0)
            w_tv = self.config.get("crypto.w_tv", 0.0)
            w_boundary = self.config.get("crypto.w_boundary", 0.0)
            w_nonface_consistency = self.config.get("crypto.w_nonface_consistency", 0.0)
            w_enc_range = self.config.get("crypto.w_enc_range", 0.0)
            w_grad = self.config.get("crypto.w_grad", 0.0)
            w_cap_src = self.config.get("crypto.w_cap_src", 0.0)
            w_cap_B = self.config.get("crypto.w_cap_B", 0.0)
            w_dec_ssim = self.config.get("crypto.w_dec_ssim", 0.0)
            w_dec_lpips = self.config.get("crypto.w_dec_lpips", 0.0)
            w_dec_floor = self.config.get("crypto.w_dec_floor", 0.0)
            w_dec_core = self.config.get("crypto.w_dec_core", 0.8)
            w_dec_boundary = self.config.get("crypto.w_dec_boundary", 0.0)
            w_dec_range = self.config.get("crypto.w_dec_range", 0.0)
            w_dec_from_enc = self.config.get("crypto.w_dec_from_enc", 0.0)
            w_dec_from_enc_id = self.config.get("crypto.w_dec_from_enc_id", 0.0)
            w_latent_cycle = self.config.get("crypto.w_latent_cycle", 0.0)
            w_region_identity_budget = self.config.get("crypto.w_region_identity_budget", 0.0)
            w_s3_dec_inv_res = self.config.get("crypto.w_s3_dec_inv_res", 0.0)
            w_s3_dec_inv_grad = self.config.get("crypto.w_s3_dec_inv_grad", 0.0)
            w_s3_dec_inv_ring = self.config.get("crypto.w_s3_dec_inv_ring", 0.0)
            w_geo_enc = self.config.get("crypto.w_geo_enc", 0.0)
            w_geo_dec = self.config.get("crypto.w_geo_dec", 0.0)
            w_geo_wrong = self.config.get("crypto.w_geo_wrong", 0.0)
            w_feature_structure_target = self.config.get("crypto.w_feature_structure_target", 0.0)
            w_feature_structure_move = self.config.get("crypto.w_feature_structure_move", 0.0)
            w_feature_structure_outline = self.config.get("crypto.w_feature_structure_outline", 0.0)
            w_flame_delta_structure = self.config.get("crypto.w_flame_delta_structure", 0.0)
            w_src_l1_away = self.config.get("crypto.w_src_l1_away", 0.0)
            w_key_margin = self.config.get("crypto.w_key_margin", 0.5)
            w_key_orth = self.config.get("crypto.w_key_orth", 0.2)
            w_key_entropy = self.config.get("crypto.w_key_entropy", 0.1)
            if disable_teacher_color_terms:
                feature_luma_when_color_disabled = bool(
                    self.config.get("crypto.feature_luma_when_color_disabled", False)
                )
                w_style = 0.0
                if not feature_luma_when_color_disabled:
                    w_feature_pixel = 0.0
                w_feature_lpips = 0.0

            warmup_steps = int(self.config.get("crypto.warmup_steps", 0))
            if warmup_steps > 0 and self.global_step < warmup_steps:
                w_cycle = self.config.get("crypto.warmup_w_cycle", w_cycle)
                w_pixel = self.config.get("crypto.warmup_w_pixel", w_pixel)
                w_id = self.config.get("crypto.warmup_w_id", w_id)
                w_away = self.config.get("crypto.warmup_w_away", w_away)
                w_wrong = self.config.get("crypto.warmup_w_wrong", w_wrong)
                w_lpips = self.config.get("crypto.warmup_w_lpips", w_lpips)
                w_cycle_id = self.config.get("crypto.warmup_w_cycle_id", w_cycle_id)
                w_wrong_id = self.config.get("crypto.warmup_w_wrong_id", w_wrong_id)
                w_wrong_sim = self.config.get("crypto.warmup_w_wrong_sim", w_wrong_sim)
                w_wrong_anchor = self.config.get("crypto.warmup_w_wrong_anchor", w_wrong_anchor)
                w_wrong_sep = self.config.get("crypto.warmup_w_wrong_sep", w_wrong_sep)
                w_wrong_feature_sep = self.config.get("crypto.warmup_w_wrong_feature_sep", w_wrong_feature_sep)
                w_wrong_c_id = self.config.get("crypto.warmup_w_wrong_c_id", w_wrong_c_id)
                w_wrong_natural = self.config.get("crypto.warmup_w_wrong_natural", w_wrong_natural)
                w_spot = self.config.get("crypto.warmup_w_spot", w_spot)
                w_anon_hard = self.config.get("crypto.warmup_w_anon_hard", w_anon_hard)
                w_anon_floor = self.config.get("crypto.warmup_w_anon_floor", w_anon_floor)
                w_ac_rebound = self.config.get("crypto.warmup_w_ac_rebound", w_ac_rebound)
                w_mid_id = self.config.get("crypto.warmup_w_mid_id", w_mid_id)
                w_style = self.config.get("crypto.warmup_w_style", w_style)
                w_feature_pixel = self.config.get("crypto.warmup_w_feature_pixel", w_feature_pixel)
                w_feature_lpips = self.config.get("crypto.warmup_w_feature_lpips", w_feature_lpips)
                w_region_id_carrier = self.config.get("crypto.warmup_w_region_id_carrier", w_region_id_carrier)
                w_region_luma_stat = self.config.get("crypto.warmup_w_region_luma_stat", w_region_luma_stat)
                w_region_grad_stat = self.config.get("crypto.warmup_w_region_grad_stat", w_region_grad_stat)
                w_region_lowfreq = self.config.get("crypto.warmup_w_region_lowfreq", w_region_lowfreq)
                w_region_source_floor = self.config.get("crypto.warmup_w_region_source_floor", w_region_source_floor)
                w_identity_direction = self.config.get("crypto.warmup_w_identity_direction", w_identity_direction)
                w_visible_direction = self.config.get("crypto.warmup_w_visible_feature_direction", w_visible_direction)
                w_eye_luma = self.config.get("crypto.warmup_w_eye_luma", w_eye_luma)
                w_eye_spec = self.config.get("crypto.warmup_w_eye_spec", w_eye_spec)
                w_eye_smooth = self.config.get("crypto.warmup_w_eye_smooth", w_eye_smooth)
                w_oral_luma = self.config.get("crypto.warmup_w_oral_luma", w_oral_luma)
                w_oral_spec = self.config.get("crypto.warmup_w_oral_spec", w_oral_spec)
                w_oral_smooth = self.config.get("crypto.warmup_w_oral_smooth", w_oral_smooth)
                w_oral_darkshift = self.config.get("crypto.warmup_w_oral_darkshift", w_oral_darkshift)
                w_id_balance = self.config.get("crypto.warmup_w_id_balance", w_id_balance)
                w_skin_tone = self.config.get("crypto.warmup_w_skin_tone", w_skin_tone)
                w_chroma_anchor = self.config.get("crypto.warmup_w_chroma_anchor", w_chroma_anchor)
                w_dec_chroma_anchor = self.config.get("crypto.warmup_w_dec_chroma_anchor", w_dec_chroma_anchor)
                w_wrong_chroma_anchor = self.config.get("crypto.warmup_w_wrong_chroma_anchor", w_wrong_chroma_anchor)
                w_red_balance = self.config.get("crypto.warmup_w_red_balance", w_red_balance)
                w_highlight = self.config.get("crypto.warmup_w_highlight", w_highlight)
                w_dec_highlight = self.config.get("crypto.warmup_w_dec_highlight", w_dec_highlight)
                w_wrong_highlight = self.config.get("crypto.warmup_w_wrong_highlight", w_wrong_highlight)
                w_color_outlier = self.config.get("crypto.warmup_w_color_outlier", w_color_outlier)
                w_patch_artifact = self.config.get("crypto.warmup_w_patch_artifact", w_patch_artifact)
                w_struct_artifact = self.config.get("crypto.warmup_w_struct_artifact", w_struct_artifact)
                w_id_clean_guard = self.config.get("crypto.warmup_w_id_clean_guard", w_id_clean_guard)
                w_wrong_to_c = self.config.get("crypto.warmup_w_wrong_to_c", w_wrong_to_c)
                w_teacher_avoid = self.config.get("crypto.warmup_w_teacher_avoid", w_teacher_avoid)
                w_tv = self.config.get("crypto.warmup_w_tv", w_tv)
                w_boundary = self.config.get("crypto.warmup_w_boundary", w_boundary)
                w_nonface_consistency = self.config.get("crypto.warmup_w_nonface_consistency", w_nonface_consistency)
                w_enc_range = self.config.get("crypto.warmup_w_enc_range", w_enc_range)
                w_grad = self.config.get("crypto.warmup_w_grad", w_grad)
                w_cap_src = self.config.get("crypto.warmup_w_cap_src", w_cap_src)
                w_cap_B = self.config.get("crypto.warmup_w_cap_B", w_cap_B)
                w_dec_ssim = self.config.get("crypto.warmup_w_dec_ssim", w_dec_ssim)
                w_dec_lpips = self.config.get("crypto.warmup_w_dec_lpips", w_dec_lpips)
                w_dec_floor = self.config.get("crypto.warmup_w_dec_floor", w_dec_floor)
                w_dec_core = self.config.get("crypto.warmup_w_dec_core", w_dec_core)
                w_dec_boundary = self.config.get("crypto.warmup_w_dec_boundary", w_dec_boundary)
                w_dec_range = self.config.get("crypto.warmup_w_dec_range", w_dec_range)
                w_dec_from_enc = self.config.get("crypto.warmup_w_dec_from_enc", w_dec_from_enc)
                w_dec_from_enc_id = self.config.get("crypto.warmup_w_dec_from_enc_id", w_dec_from_enc_id)
                w_latent_cycle = self.config.get("crypto.warmup_w_latent_cycle", w_latent_cycle)
                w_region_identity_budget = self.config.get(
                    "crypto.warmup_w_region_identity_budget",
                    w_region_identity_budget,
                )
                w_s3_dec_inv_res = self.config.get("crypto.warmup_w_s3_dec_inv_res", w_s3_dec_inv_res)
                w_s3_dec_inv_grad = self.config.get("crypto.warmup_w_s3_dec_inv_grad", w_s3_dec_inv_grad)
                w_s3_dec_inv_ring = self.config.get("crypto.warmup_w_s3_dec_inv_ring", w_s3_dec_inv_ring)
                w_geo_enc = self.config.get("crypto.warmup_w_geo_enc", w_geo_enc)
                w_geo_dec = self.config.get("crypto.warmup_w_geo_dec", w_geo_dec)
                w_geo_wrong = self.config.get("crypto.warmup_w_geo_wrong", w_geo_wrong)
                w_src_l1_away = self.config.get("crypto.warmup_w_src_l1_away", w_src_l1_away)
                w_key_margin = self.config.get("crypto.warmup_w_key_margin", w_key_margin)
                w_key_orth = self.config.get("crypto.warmup_w_key_orth", w_key_orth)
                w_key_entropy = self.config.get("crypto.warmup_w_key_entropy", w_key_entropy)
                if disable_teacher_color_terms:
                    feature_luma_when_color_disabled = bool(
                        self.config.get("crypto.feature_luma_when_color_disabled", False)
                    )
                    w_style = 0.0
                    if not feature_luma_when_color_disabled:
                        w_feature_pixel = 0.0
                    w_feature_lpips = 0.0

            if wrong_guard_only:


                w_wrong_sim_cap_cfg = self.config.get("crypto.wrong_guard_only_w_wrong_sim_cap", None)
                if w_wrong_sim_cap_cfg is None:
                    w_wrong_sim_cap = min(max(float(w_wrong_sim), 0.03), 0.12)
                else:
                    w_wrong_sim_cap = float(w_wrong_sim_cap_cfg)
                w_wrong_sep_cap_cfg = self.config.get("crypto.wrong_guard_only_w_wrong_sep_cap", None)
                if w_wrong_sep_cap_cfg is None:
                    w_wrong_sep_cap = min(max(float(w_wrong_sep), 0.0), 0.08)
                else:
                    w_wrong_sep_cap = float(w_wrong_sep_cap_cfg)
                w_wrong_sim = min(w_wrong_sim, max(w_wrong_sim_cap, 0.0))
                w_wrong_anchor = 0.0
                w_wrong_sep = min(w_wrong_sep, max(w_wrong_sep_cap, 0.0))
                w_wrong_c_id = 0.0
                w_wrong_natural_cap = float(self.config.get("crypto.wrong_guard_only_w_wrong_natural_cap", 0.18))
                w_wrong_natural = min(w_wrong_natural, max(w_wrong_natural_cap, 0.0))

            if wrong_to_c_enable:
                w_wrong_anchor = 0.0
                w_wrong_sep = 0.0
                w_wrong_c_id = 0.0


            if self.config.get("crypto.adaptive_anon_boost", False):
                boost_target = float(self.config.get("crypto.adaptive_anon_target", self.config.get("crypto.src_cap", 0.3)))
                boost_slope = float(self.config.get("crypto.adaptive_anon_slope", 2.0))
                boost_max = float(self.config.get("crypto.adaptive_anon_max", 2.5))


                if warmup_steps > 0 and self.global_step < warmup_steps:
                    boost_max = min(
                        boost_max,
                        float(self.config.get("crypto.warmup_adaptive_anon_max", 1.8)),
                    )
                over = torch.clamp(sim_A_C.detach() - boost_target, min=0.0)
                metric_anon_raw = torch.clamp(1.0 + boost_slope * over, min=1.0, max=boost_max)
                metric_anon_boost = metric_anon_raw


                if self.config.get("crypto.adaptive_anon_smooth", True):
                    anon_momentum = float(self.config.get("crypto.adaptive_anon_momentum", 0.90))
                    anon_momentum = min(max(anon_momentum, 0.0), 0.999)
                    anon_max_delta = float(self.config.get("crypto.adaptive_anon_max_delta", 0.22))
                    anon_max_delta = max(anon_max_delta, 0.0)
                    prev_boost = self._anon_boost_ema
                    if prev_boost is None:
                        prev_boost = metric_anon_raw.detach()
                    if self._in_eval:
                        metric_anon_boost = prev_boost
                    else:
                        smoothed = anon_momentum * prev_boost + (1.0 - anon_momentum) * metric_anon_raw
                        if anon_max_delta > 0:
                            lo = prev_boost - anon_max_delta
                            hi = prev_boost + anon_max_delta
                            smoothed = torch.clamp(smoothed, min=lo, max=hi)
                        self._anon_boost_ema = smoothed.detach()
                        metric_anon_boost = smoothed


            if self.config.get("crypto.adaptive_recon_balance", False):
                recon_target = float(self.config.get("crypto.adaptive_recon_target", self.config.get("crypto.dec_sim_floor", 0.88)))
                recon_slope = float(self.config.get("crypto.adaptive_recon_slope", 2.0))
                recon_min = float(self.config.get("crypto.adaptive_recon_min", 0.6))
                recon_boost_max = float(self.config.get("crypto.adaptive_recon_boost_max", 1.8))
                shortfall = torch.clamp(recon_target - sim_A_Ahat.detach(), min=0.0)
                metric_quality_guard = torch.clamp(1.0 - recon_slope * shortfall, min=recon_min, max=1.0)
                metric_recon_boost = torch.clamp(1.0 + recon_slope * shortfall, min=1.0, max=recon_boost_max)


            if self.config.get("crypto.adaptive_natural_guard", False):
                nat_low = float(self.config.get("crypto.adaptive_natural_low_ac", 0.10))
                nat_full = float(self.config.get("crypto.adaptive_natural_full_ac", 0.22))
                nat_min = float(self.config.get("crypto.adaptive_natural_min", 0.45))
                nat_recon_gain = float(self.config.get("crypto.adaptive_natural_recon_gain", 2.0))
                nat_recon_max = float(self.config.get("crypto.adaptive_natural_recon_max", 2.0))
                nat_span = max(nat_full - nat_low, 1e-6)
                nat_ratio = torch.clamp((sim_A_C.detach() - nat_low) / nat_span, min=0.0, max=1.0)
                metric_natural_guard = torch.clamp(nat_min + (1.0 - nat_min) * nat_ratio, min=nat_min, max=1.0)
                nat_shortfall = torch.clamp(nat_full - sim_A_C.detach(), min=0.0)
                metric_natural_recon_boost = torch.clamp(
                    1.0 + nat_recon_gain * nat_shortfall, min=1.0, max=nat_recon_max
                )


            if self.config.get("crypto.adaptive_wrong_guard", False):
                wrong_nat_target = float(self.config.get("crypto.adaptive_wrong_natural_target", 0.02))
                wrong_nat_slope = float(self.config.get("crypto.adaptive_wrong_natural_slope", 8.0))
                wrong_guard_min = float(self.config.get("crypto.adaptive_wrong_guard_min", 0.5))
                wrong_nat_boost_max = float(self.config.get("crypto.adaptive_wrong_natural_boost_max", 2.2))
                wrong_excess = torch.clamp(loss_wrong_natural.detach() - wrong_nat_target, min=0.0)
                metric_wrong_guard = torch.clamp(1.0 - wrong_nat_slope * wrong_excess, min=wrong_guard_min, max=1.0)
                metric_wrong_nat_boost = torch.clamp(1.0 + wrong_nat_slope * wrong_excess, min=1.0, max=wrong_nat_boost_max)


            if self.config.get("crypto.adaptive_target_guard", False):
                target_upper = float(self.config.get("crypto.adaptive_target_upper", 0.62))
                target_slope = float(self.config.get("crypto.adaptive_target_slope", 2.0))
                target_min = float(self.config.get("crypto.adaptive_target_min", 0.45))
                avoid_slope = float(self.config.get("crypto.adaptive_target_avoid_slope", 2.0))
                avoid_max = float(self.config.get("crypto.adaptive_target_avoid_max", 1.8))
                target_over = torch.clamp(sim_C_target.detach() - target_upper, min=0.0)
                metric_target_guard = torch.clamp(1.0 - target_slope * target_over, min=target_min, max=1.0)
                metric_target_avoid_boost = torch.clamp(1.0 + avoid_slope * target_over, min=1.0, max=avoid_max)


            if self.config.get("crypto.pair_aware_enable", False):
                pair_ahat_target = float(self.config.get("crypto.pair_ahat_target", 0.945))
                pair_ahat_span = max(float(self.config.get("crypto.pair_ahat_span", 0.04)), 1e-6)
                pair_nonface_low = float(self.config.get("crypto.pair_nonface_low", 0.24))
                pair_nonface_high = float(self.config.get("crypto.pair_nonface_high", 0.40))
                pair_nonface_span = max(pair_nonface_high - pair_nonface_low, 1e-6)
                pair_spot_low = float(self.config.get("crypto.pair_spot_low", 0.01))
                pair_spot_high = float(self.config.get("crypto.pair_spot_high", 0.08))
                pair_spot_span = max(pair_spot_high - pair_spot_low, 1e-6)
                pair_cb_target = float(self.config.get("crypto.pair_cb_target", 0.52))
                pair_cb_span = max(float(self.config.get("crypto.pair_cb_span", 0.20)), 1e-6)

                diff_ahat = torch.clamp((pair_ahat_target - sim_A_Ahat.detach()) / pair_ahat_span, min=0.0, max=1.0)
                diff_nonface = torch.clamp((metric_nonface_l1.detach() - pair_nonface_low) / pair_nonface_span, min=0.0, max=1.0)
                diff_spot = torch.clamp((loss_spot.detach() - pair_spot_low) / pair_spot_span, min=0.0, max=1.0)
                diff_cb = torch.clamp((pair_cb_target - sim_C_B.detach()) / pair_cb_span, min=0.0, max=1.0)

                w_ahat = float(self.config.get("crypto.pair_difficulty_w_ahat", 0.36))
                w_nonface = float(self.config.get("crypto.pair_difficulty_w_nonface", 0.30))
                w_spot_local = float(self.config.get("crypto.pair_difficulty_w_spot", 0.20))
                w_cb = float(self.config.get("crypto.pair_difficulty_w_cb", 0.14))
                w_sum = max(w_ahat + w_nonface + w_spot_local + w_cb, 1e-6)
                metric_pair_difficulty = (
                    w_ahat * diff_ahat
                    + w_nonface * diff_nonface
                    + w_spot_local * diff_spot
                    + w_cb * diff_cb
                ) / w_sum
                metric_pair_difficulty = torch.clamp(metric_pair_difficulty, min=0.0, max=1.0)

                pair_momentum = float(self.config.get("crypto.pair_difficulty_momentum", 0.92))
                pair_momentum = min(max(pair_momentum, 0.0), 0.999)
                prev_pair = self._pair_difficulty_ema
                if prev_pair is None:
                    prev_pair = metric_pair_difficulty.detach()
                if self._in_eval:
                    metric_pair_difficulty = prev_pair
                else:
                    smoothed_pair = pair_momentum * prev_pair + (1.0 - pair_momentum) * metric_pair_difficulty
                    self._pair_difficulty_ema = smoothed_pair.detach()
                    metric_pair_difficulty = smoothed_pair

                pair_teacher_gain = float(self.config.get("crypto.pair_teacher_gain", 0.70))
                pair_teacher_max = max(float(self.config.get("crypto.pair_teacher_max", 1.8)), 1.0)
                pair_natural_gain = float(self.config.get("crypto.pair_natural_gain", 0.90))
                pair_natural_max = max(float(self.config.get("crypto.pair_natural_max", 2.2)), 1.0)
                pair_anon_damp_gain = float(self.config.get("crypto.pair_anon_damp_gain", 0.60))
                pair_anon_damp_min = min(max(float(self.config.get("crypto.pair_anon_damp_min", 0.55)), 0.0), 1.0)
                pair_wrong_damp_gain = float(self.config.get("crypto.pair_wrong_damp_gain", 0.35))
                pair_wrong_damp_min = min(max(float(self.config.get("crypto.pair_wrong_damp_min", 0.65)), 0.0), 1.0)
                pair_nonface_damp_gain = float(self.config.get("crypto.pair_nonface_damp_gain", 0.45))
                pair_nonface_damp_min = min(max(float(self.config.get("crypto.pair_nonface_damp_min", 0.60)), 0.0), 1.0)

                metric_pair_teacher_boost = torch.clamp(
                    1.0 + pair_teacher_gain * metric_pair_difficulty,
                    min=1.0,
                    max=pair_teacher_max,
                )
                metric_pair_natural_boost = torch.clamp(
                    1.0 + pair_natural_gain * metric_pair_difficulty,
                    min=1.0,
                    max=pair_natural_max,
                )
                metric_pair_anon_damp = torch.clamp(
                    1.0 - pair_anon_damp_gain * metric_pair_difficulty,
                    min=pair_anon_damp_min,
                    max=1.0,
                )
                metric_pair_wrong_damp = torch.clamp(
                    1.0 - pair_wrong_damp_gain * metric_pair_difficulty,
                    min=pair_wrong_damp_min,
                    max=1.0,
                )
                metric_pair_nonface_damp = torch.clamp(
                    1.0 - pair_nonface_damp_gain * metric_pair_difficulty,
                    min=pair_nonface_damp_min,
                    max=1.0,
                )


            if self.config.get("crypto.artifact_adaptive_enable", False):
                def _unit_pressure(value, low_key, high_key, default_low, default_high):
                    low = float(self.config.get(low_key, default_low))
                    high = float(self.config.get(high_key, default_high))
                    span = max(high - low, 1e-6)
                    return torch.clamp((value.detach() - low) / span, min=0.0, max=1.0)

                art_spot = _unit_pressure(
                    loss_spot,
                    "crypto.artifact_spot_low",
                    "crypto.artifact_spot_high",
                    0.010,
                    0.060,
                )
                art_highlight = _unit_pressure(
                    metric_highlight_coverage,
                    "crypto.artifact_highlight_low",
                    "crypto.artifact_highlight_high",
                    0.100,
                    0.260,
                )
                art_skin_luma = _unit_pressure(
                    metric_skin_luma_gap,
                    "crypto.artifact_skin_luma_low",
                    "crypto.artifact_skin_luma_high",
                    0.025,
                    0.075,
                )
                art_skin_chroma = _unit_pressure(
                    metric_skin_chroma_gap,
                    "crypto.artifact_skin_chroma_low",
                    "crypto.artifact_skin_chroma_high",
                    0.012,
                    0.040,
                )
                art_skin = torch.maximum(art_skin_luma, art_skin_chroma)
                art_chroma = _unit_pressure(
                    metric_chroma_gap,
                    "crypto.artifact_chroma_low",
                    "crypto.artifact_chroma_high",
                    0.004,
                    0.014,
                )
                art_eye_luma = _unit_pressure(
                    metric_eye_luma_gap,
                    "crypto.artifact_eye_luma_low",
                    "crypto.artifact_eye_luma_high",
                    0.050,
                    0.140,
                )
                art_eye_spec = _unit_pressure(
                    metric_eye_spec_peak,
                    "crypto.artifact_eye_spec_low",
                    "crypto.artifact_eye_spec_high",
                    0.120,
                    0.300,
                )
                art_eye = torch.maximum(art_eye_luma, art_eye_spec)
                art_patch_luma = _unit_pressure(
                    metric_patch_luma_gap,
                    "crypto.artifact_patch_luma_low",
                    "crypto.artifact_patch_luma_high",
                    0.060,
                    0.120,
                )
                art_patch_grad = _unit_pressure(
                    metric_patch_grad_gap,
                    "crypto.artifact_patch_grad_low",
                    "crypto.artifact_patch_grad_high",
                    0.008,
                    0.026,
                )
                art_patch = torch.maximum(art_patch_luma, art_patch_grad)
                art_struct_luma = _unit_pressure(
                    metric_struct_luma_gap,
                    "crypto.artifact_struct_luma_low",
                    "crypto.artifact_struct_luma_high",
                    0.030,
                    0.070,
                )
                art_struct_grad = _unit_pressure(
                    metric_struct_grad_gap,
                    "crypto.artifact_struct_grad_low",
                    "crypto.artifact_struct_grad_high",
                    0.012,
                    0.040,
                )
                art_struct_edge = _unit_pressure(
                    metric_struct_edge_gap,
                    "crypto.artifact_struct_edge_low",
                    "crypto.artifact_struct_edge_high",
                    0.006,
                    0.026,
                )
                art_struct = torch.maximum(art_struct_luma, torch.maximum(art_struct_grad, art_struct_edge))
                art_oral_luma = _unit_pressure(
                    metric_oral_luma_gap,
                    "crypto.artifact_oral_luma_low",
                    "crypto.artifact_oral_luma_high",
                    0.035,
                    0.085,
                )
                art_oral_spec = _unit_pressure(
                    metric_oral_spec_peak,
                    "crypto.artifact_oral_spec_low",
                    "crypto.artifact_oral_spec_high",
                    0.090,
                    0.260,
                )
                art_oral = torch.maximum(art_oral_luma, art_oral_spec)
                metric_oral_artifact_pressure = art_oral.detach()

                w_art_spot = float(self.config.get("crypto.artifact_w_spot", 0.28))
                w_art_highlight = float(self.config.get("crypto.artifact_w_highlight", 0.24))
                w_art_skin = float(self.config.get("crypto.artifact_w_skin", 0.18))
                w_art_chroma = float(self.config.get("crypto.artifact_w_chroma", 0.15))
                w_art_eye = float(self.config.get("crypto.artifact_w_eye", 0.15))
                w_art_oral = float(self.config.get("crypto.artifact_w_oral", 0.18))
                w_art_patch = float(self.config.get("crypto.artifact_w_patch", 0.25))
                w_art_struct = float(self.config.get("crypto.artifact_w_struct", 0.35))
                w_art_sum = max(
                    w_art_spot
                    + w_art_highlight
                    + w_art_skin
                    + w_art_chroma
                    + w_art_eye
                    + w_art_oral
                    + w_art_patch
                    + w_art_struct,
                    1e-6,
                )
                artifact_weighted = torch.clamp(
                    (
                        w_art_spot * art_spot
                        + w_art_highlight * art_highlight
                        + w_art_skin * art_skin
                        + w_art_chroma * art_chroma
                        + w_art_eye * art_eye
                        + w_art_oral * art_oral
                        + w_art_patch * art_patch
                        + w_art_struct * art_struct
                    )
                    / w_art_sum,
                    min=0.0,
                    max=1.0,
                )
                highlight_peak_scale = float(self.config.get("crypto.artifact_highlight_peak_scale", 0.55))
                highlight_peak_scale = min(max(highlight_peak_scale, 0.0), 1.0)
                artifact_peak = torch.maximum(
                    torch.maximum(torch.maximum(torch.maximum(art_spot, art_skin), art_patch), art_struct),
                    torch.maximum(
                        torch.maximum(art_chroma, art_oral),
                        torch.maximum(art_eye, highlight_peak_scale * art_highlight),
                    ),
                )
                artifact_peak_mix = float(self.config.get("crypto.artifact_peak_mix", 0.35))
                artifact_peak_mix = min(max(artifact_peak_mix, 0.0), 1.0)
                artifact_raw = torch.clamp(
                    (1.0 - artifact_peak_mix) * artifact_weighted + artifact_peak_mix * artifact_peak,
                    min=0.0,
                    max=1.0,
                )
                if bool(self.config.get("crypto.eye_shortcut_to_artifact_pressure", False)):
                    eye_art_scale = min(
                        max(float(self.config.get("crypto.eye_shortcut_artifact_scale", 1.0)), 0.0),
                        1.0,
                    )
                    artifact_raw = torch.maximum(
                        artifact_raw,
                        torch.clamp(metric_eye_shortcut_pressure.detach() * eye_art_scale, min=0.0, max=1.0),
                    )
                if bool(self.config.get("crypto.id_clean_artifact_pressure_enable", True)):


                    id_art_terms = []
                    if bool(self.config.get("crypto.id_clean_artifact_pressure_use_luma", True)):
                        id_art_terms.append(
                            _unit_pressure(
                                metric_id_clean_luma_gap,
                                "crypto.id_clean_artifact_luma_low",
                                "crypto.id_clean_artifact_luma_high",
                                0.045,
                                0.090,
                            )
                        )
                    if bool(self.config.get("crypto.id_clean_artifact_pressure_use_struct", True)):
                        id_art_terms.append(
                            _unit_pressure(
                                metric_id_clean_struct_gap,
                                "crypto.id_clean_artifact_struct_low",
                                "crypto.id_clean_artifact_struct_high",
                                0.010,
                                0.026,
                            )
                        )
                    if bool(self.config.get("crypto.id_clean_artifact_pressure_use_color", True)):
                        id_art_terms.append(
                            _unit_pressure(
                                metric_id_clean_color_gap,
                                "crypto.id_clean_artifact_color_low",
                                "crypto.id_clean_artifact_color_high",
                                0.006,
                                0.018,
                            )
                        )
                    if bool(self.config.get("crypto.id_clean_artifact_pressure_use_highlight", True)):
                        id_art_terms.append(
                            _unit_pressure(
                                metric_id_clean_highlight_peak,
                                "crypto.id_clean_artifact_highlight_low",
                                "crypto.id_clean_artifact_highlight_high",
                                0.012,
                                0.045,
                            )
                        )
                    if len(id_art_terms) > 0:
                        metric_id_artifact_pressure = torch.clamp(
                            torch.stack([term.reshape(()) for term in id_art_terms]).max(),
                            min=0.0,
                            max=1.0,
                        )

                if bool(self.config.get("crypto.id_clean_guard_global_artifact_pressure", True)):
                    id_pressure_scale = min(
                        max(float(self.config.get("crypto.id_clean_artifact_pressure_scale", 0.75)), 0.0),
                        1.0,
                    )
                    artifact_raw = torch.maximum(artifact_raw, metric_id_artifact_pressure * id_pressure_scale)

                artifact_momentum = float(self.config.get("crypto.artifact_momentum", 0.90))
                artifact_momentum = min(max(artifact_momentum, 0.0), 0.999)
                prev_artifact = self._artifact_pressure_ema
                if prev_artifact is None:
                    prev_artifact = artifact_raw.detach()
                elif torch.is_tensor(prev_artifact):
                    prev_artifact = prev_artifact.to(artifact_raw.device)
                else:
                    prev_artifact = torch.tensor(float(prev_artifact), device=artifact_raw.device)

                if self._in_eval:
                    metric_artifact_pressure = prev_artifact
                else:
                    smoothed_artifact = artifact_momentum * prev_artifact + (1.0 - artifact_momentum) * artifact_raw
                    max_delta = max(float(self.config.get("crypto.artifact_max_delta", 0.16)), 0.0)
                    if max_delta > 0:
                        smoothed_artifact = torch.minimum(
                            torch.maximum(smoothed_artifact, prev_artifact - max_delta),
                            prev_artifact + max_delta,
                        )
                    self._artifact_pressure_ema = smoothed_artifact.detach()
                    metric_artifact_pressure = smoothed_artifact

                artifact_nat_gain = float(self.config.get("crypto.artifact_natural_gain", 0.95))
                artifact_nat_max = max(float(self.config.get("crypto.artifact_natural_max", 2.35)), 1.0)
                artifact_teacher_gain = float(self.config.get("crypto.artifact_teacher_damp_gain", 0.55))
                artifact_teacher_min = min(max(float(self.config.get("crypto.artifact_teacher_damp_min", 0.52)), 0.0), 1.0)
                artifact_anon_gain = float(self.config.get("crypto.artifact_anon_damp_gain", 0.45))
                artifact_anon_min = min(max(float(self.config.get("crypto.artifact_anon_damp_min", 0.62)), 0.0), 1.0)
                artifact_wrong_gain = float(self.config.get("crypto.artifact_wrong_damp_gain", 0.25))
                artifact_wrong_min = min(max(float(self.config.get("crypto.artifact_wrong_damp_min", 0.70)), 0.0), 1.0)

                metric_artifact_natural_boost = torch.clamp(
                    1.0 + artifact_nat_gain * metric_artifact_pressure,
                    min=1.0,
                    max=artifact_nat_max,
                )
                metric_artifact_teacher_damp = torch.clamp(
                    1.0 - artifact_teacher_gain * metric_artifact_pressure,
                    min=artifact_teacher_min,
                    max=1.0,
                )
                metric_artifact_anon_damp = torch.clamp(
                    1.0 - artifact_anon_gain * metric_artifact_pressure,
                    min=artifact_anon_min,
                    max=1.0,
                )
                metric_artifact_wrong_damp = torch.clamp(
                    1.0 - artifact_wrong_gain * metric_artifact_pressure,
                    min=artifact_wrong_min,
                    max=1.0,
                )


            def _phase(prefix):
                start = int(self.config.get(f"crypto.{prefix}_start_step", 0))
                ramp = int(self.config.get(f"crypto.{prefix}_ramp_steps", 0))
                if self.global_step < start:
                    return 0.0
                if ramp <= 0:
                    return 1.0
                p = float(self.global_step - start) / float(ramp)
                if p < 0.0:
                    return 0.0
                if p > 1.0:
                    return 1.0
                return p

            away_phase = _phase("away")
            wrong_phase = _phase("wrong")
            wrong_to_c_phase = _phase("wrong_to_c")
            target_phase = _phase("target")
            s3_phase = _phase("s3")
            s4_phase = _phase("s4")
            direct_id_phase = _phase("direct_id")
            if b3_enable:
                nonface_start_step = int(self.config.get("crypto.b3_nonface_start_step", self.config.get("crypto.nonface_start_step", 0)))
                nonface_ramp_steps = int(self.config.get("crypto.b3_nonface_ramp_steps", self.config.get("crypto.nonface_ramp_steps", 0)))
            else:
                nonface_start_step = int(self.config.get("crypto.nonface_start_step", 0))
                nonface_ramp_steps = int(self.config.get("crypto.nonface_ramp_steps", 0))
            if self.global_step < nonface_start_step:
                nonface_phase = 0.0
            elif nonface_ramp_steps <= 0:
                nonface_phase = 1.0
            else:
                nonface_phase = float(self.global_step - nonface_start_step) / float(nonface_ramp_steps)
                nonface_phase = min(max(nonface_phase, 0.0), 1.0)


            s2_two_stage_enable = bool(self.config.get("crypto.s2_two_stage_enable", False))
            s2_stage2_gate = 1.0
            if s2_two_stage_enable:
                s2_stage2_start_step = int(self.config.get("crypto.s2_stage2_start_step", 1700))
                s2_stage2_ramp_steps = int(self.config.get("crypto.s2_stage2_ramp_steps", 350))
                s2_stage2_start_step = max(s2_stage2_start_step, 0)
                s2_stage2_ramp_steps = max(s2_stage2_ramp_steps, 0)
                if self.global_step < s2_stage2_start_step:
                    s2_stage2_gate = 0.0
                elif s2_stage2_ramp_steps <= 0:
                    s2_stage2_gate = 1.0
                else:
                    s2_stage2_gate = float(self.global_step - s2_stage2_start_step) / float(s2_stage2_ramp_steps)
                    s2_stage2_gate = min(max(s2_stage2_gate, 0.0), 1.0)

                away_phase = away_phase * s2_stage2_gate
                wrong_phase = wrong_phase * s2_stage2_gate

                s2_target_phase_min = float(self.config.get("crypto.s2_target_phase_min", 0.35))
                s2_target_phase_min = min(max(s2_target_phase_min, 0.0), 1.0)
                target_phase = target_phase * (s2_target_phase_min + (1.0 - s2_target_phase_min) * s2_stage2_gate)

                s2_nonface_phase_min = float(self.config.get("crypto.s2_nonface_phase_min", 0.20))
                s2_nonface_phase_min = min(max(s2_nonface_phase_min, 0.0), 1.0)
                nonface_phase = nonface_phase * (s2_nonface_phase_min + (1.0 - s2_nonface_phase_min) * s2_stage2_gate)


            b6_stage2_gate = 1.0
            if b6_two_stage_enable:
                b6_stage2_start_step = int(self.config.get("crypto.b6_stage2_start_step", 1800))
                b6_stage2_ramp_steps = int(self.config.get("crypto.b6_stage2_ramp_steps", 300))
                b6_stage2_start_step = max(b6_stage2_start_step, 0)
                b6_stage2_ramp_steps = max(b6_stage2_ramp_steps, 0)
                if self.global_step < b6_stage2_start_step:
                    b6_stage2_gate = 0.0
                elif b6_stage2_ramp_steps <= 0:
                    b6_stage2_gate = 1.0
                else:
                    b6_stage2_gate = float(self.global_step - b6_stage2_start_step) / float(b6_stage2_ramp_steps)
                    b6_stage2_gate = min(max(b6_stage2_gate, 0.0), 1.0)
                away_phase = away_phase * b6_stage2_gate
                wrong_phase = wrong_phase * b6_stage2_gate
                nonface_phase = nonface_phase * b6_stage2_gate

            away_phase = min(max(away_phase, 0.0), float(self.config.get("crypto.away_phase_cap", 1.0)))
            wrong_phase = min(max(wrong_phase, 0.0), float(self.config.get("crypto.wrong_phase_cap", 1.0)))
            wrong_to_c_phase = min(max(wrong_to_c_phase, 0.0), float(self.config.get("crypto.wrong_to_c_phase_cap", 1.0)))
            wrong_to_c_phase_floor = float(self.config.get("crypto.wrong_to_c_phase_floor", 0.25))
            wrong_to_c_phase_floor = min(max(wrong_to_c_phase_floor, 0.0), 1.0)
            if wrong_to_c_phase > 0.0 and wrong_to_c_phase_floor > 0.0:
                wrong_to_c_phase = max(wrong_to_c_phase, wrong_to_c_phase_floor)
            wrong_phase_floor = float(self.config.get("crypto.wrong_phase_floor", 0.0))
            wrong_phase_floor = min(max(wrong_phase_floor, 0.0), 1.0)
            if s2_two_stage_enable and bool(self.config.get("crypto.wrong_phase_floor_respect_s2_gate", False)):
                wrong_phase_floor = wrong_phase_floor * float(s2_stage2_gate)
            if wrong_phase > 0.0 and wrong_phase_floor > 0.0:
                wrong_phase = max(wrong_phase, wrong_phase_floor)
            target_phase = min(max(target_phase, 0.0), float(self.config.get("crypto.target_phase_cap", 1.0)))
            direct_id_phase = min(
                max(direct_id_phase, 0.0),
                float(self.config.get("crypto.direct_id_phase_cap", 1.0)),
            )
            metric_direct_id_phase = torch.tensor(direct_id_phase, device=metric_anon_boost.device)
            if bool(self.config.get("crypto.direct_id_artifact_gate_enable", False)):
                direct_art_low = float(self.config.get("crypto.direct_id_artifact_low", 0.14))
                direct_art_high = float(self.config.get("crypto.direct_id_artifact_high", 0.42))
                if direct_art_high <= direct_art_low:
                    direct_art_high = direct_art_low + 1e-6
                direct_art_gate = torch.clamp(
                    (direct_art_high - metric_artifact_pressure.detach()) / (direct_art_high - direct_art_low),
                    min=0.0,
                    max=1.0,
                )
                direct_floor = min(max(float(self.config.get("crypto.direct_id_artifact_floor", 0.08)), 0.0), 1.0)
                metric_direct_id_phase = metric_direct_id_phase * (
                    direct_floor + (1.0 - direct_floor) * direct_art_gate
                )
            if b3_enable:
                nonface_phase_min = float(self.config.get("crypto.b3_nonface_phase_min", self.config.get("crypto.nonface_phase_min", 0.30)))
            else:
                nonface_phase_min = float(self.config.get("crypto.nonface_phase_min", 1.0))
            nonface_phase_min = min(max(nonface_phase_min, 0.0), 1.0)
            nonface_phase_eff = nonface_phase_min + (1.0 - nonface_phase_min) * nonface_phase
            nonface_phase_eff = min(max(nonface_phase_eff, 0.0), 1.0)
            if b6_two_stage_enable:
                nonface_phase_eff = nonface_phase_eff * b6_stage2_gate

            s3_phase = min(max(s3_phase, 0.0), 1.0)
            s4_phase = min(max(s4_phase, 0.0), 1.0)


            if bool(self.config.get("crypto.target_phase_guard", True)) and has_target_supervision:
                gate_min = float(self.config.get("crypto.target_phase_min_sim", 0.28))
                gate_full = float(self.config.get("crypto.target_phase_full_sim", 0.48))
                gate_denom = max(gate_full - gate_min, 1e-6)
                metric_target_phase_guard = torch.clamp(
                    (sim_C_target.detach() - gate_min) / gate_denom,
                    min=0.0,
                    max=1.0,
                )
            else:
                metric_target_phase_guard = torch.tensor(1.0, device=metric_anon_boost.device)

            anon_guard = metric_quality_guard * metric_key_guard
            away_phase_eff = away_phase * metric_target_phase_guard
            metric_wrong_b_guard = torch.tensor(1.0, device=metric_target_phase_guard.device)
            if bool(self.config.get("crypto.wrong_phase_guard_use_C_B", True)):
                wrong_b_min = float(self.config.get("crypto.wrong_phase_min_b_sim", 0.22))
                wrong_b_full = float(self.config.get("crypto.wrong_phase_full_b_sim", 0.40))
                wrong_b_denom = max(wrong_b_full - wrong_b_min, 1e-6)
                metric_wrong_b_guard = torch.clamp(
                    (sim_C_B.detach() - wrong_b_min) / wrong_b_denom,
                    min=0.0,
                    max=1.0,
                )
                wrong_b_guard_min = float(self.config.get("crypto.wrong_phase_b_guard_min", 0.0))
                wrong_b_guard_min = min(max(wrong_b_guard_min, 0.0), 1.0)
                if wrong_phase > 0.0 and wrong_b_guard_min > 0.0:
                    metric_wrong_b_guard = torch.clamp(metric_wrong_b_guard, min=wrong_b_guard_min, max=1.0)
            wrong_phase_eff = wrong_phase * metric_target_phase_guard * metric_wrong_b_guard
            wrong_phase_eff_floor = float(self.config.get("crypto.wrong_phase_eff_floor", 0.0))
            wrong_phase_eff_floor = min(max(wrong_phase_eff_floor, 0.0), 1.0)
            if wrong_phase > 0.0 and wrong_phase_eff_floor > 0.0:
                wrong_phase_eff = torch.clamp(wrong_phase_eff, min=wrong_phase_eff_floor, max=1.0)
            if wrong_guard_only:
                wrong_guard_phase_floor = float(self.config.get("crypto.wrong_guard_only_phase_floor", 0.22))
                wrong_guard_phase_floor = min(max(wrong_guard_phase_floor, 0.0), 1.0)
                if s2_two_stage_enable and bool(self.config.get("crypto.wrong_guard_floor_respect_s2_gate", False)):
                    wrong_guard_phase_floor = wrong_guard_phase_floor * float(s2_stage2_gate)
                if wrong_phase > 0.0 and wrong_guard_phase_floor > 0.0:
                    wrong_phase_eff = torch.clamp(wrong_phase_eff, min=wrong_guard_phase_floor, max=1.0)
            if img_wrong is not None and bool(self.config.get("crypto.wrong_anti_a_emergency", True)):


                wrong_emergency_start = int(self.config.get("crypto.wrong_emergency_start_step", 0))
                if self.global_step >= wrong_emergency_start:
                    wrong_emergency_target = float(self.config.get("crypto.wrong_emergency_a_target", 0.45))
                    wrong_emergency_full = float(self.config.get("crypto.wrong_emergency_a_full", 0.75))
                    wrong_emergency_floor = float(self.config.get("crypto.wrong_emergency_phase_floor", 0.16))
                    wrong_emergency_cap = float(
                        self.config.get("crypto.wrong_emergency_phase_cap", self.config.get("crypto.wrong_phase_cap", 1.0))
                    )
                    wrong_emergency_floor = min(max(wrong_emergency_floor, 0.0), 1.0)
                    wrong_emergency_cap = min(max(wrong_emergency_cap, wrong_emergency_floor), 1.0)
                    if s2_two_stage_enable and bool(self.config.get("crypto.wrong_emergency_respect_s2_cap", True)):
                        pre_s2_cap = float(self.config.get("crypto.wrong_emergency_pre_s2_cap", 0.22))
                        pre_s2_cap = min(max(pre_s2_cap, wrong_emergency_floor), wrong_emergency_cap)
                        staged_cap = pre_s2_cap + (wrong_emergency_cap - pre_s2_cap) * float(s2_stage2_gate)
                        wrong_emergency_cap = min(wrong_emergency_cap, staged_cap)
                    wrong_emergency_ramp_steps = int(self.config.get("crypto.wrong_emergency_ramp_steps", 800))
                    if wrong_emergency_ramp_steps > 0:
                        emergency_ramp = float(self.global_step - wrong_emergency_start) / float(wrong_emergency_ramp_steps)
                        emergency_ramp = min(max(emergency_ramp, 0.0), 1.0)
                        wrong_emergency_floor = wrong_emergency_floor * emergency_ramp
                        wrong_emergency_cap = wrong_emergency_cap * emergency_ramp
                    wrong_emergency_denom = max(wrong_emergency_full - wrong_emergency_target, 1e-6)
                    wrong_emergency_t = torch.clamp(
                        (sim_A_wrong.detach() - wrong_emergency_target) / wrong_emergency_denom,
                        min=0.0,
                        max=1.0,
                    )
                    metric_wrong_emergency_phase = torch.where(
                        wrong_emergency_t > 0.0,
                        torch.clamp(
                            wrong_emergency_floor + (wrong_emergency_cap - wrong_emergency_floor) * wrong_emergency_t,
                            min=0.0,
                            max=wrong_emergency_cap,
                        ),
                        torch.zeros_like(wrong_emergency_t),
                    )
                    if bool(self.config.get("crypto.wrong_emergency_quality_gate", True)):
                        q_min = float(self.config.get("crypto.wrong_emergency_min_ahat", 0.88))
                        q_full = float(self.config.get("crypto.wrong_emergency_full_ahat", 0.94))
                        q_floor = float(self.config.get("crypto.wrong_emergency_quality_floor", 0.35))
                        q_floor = min(max(q_floor, 0.0), 1.0)
                        q_denom = max(q_full - q_min, 1e-6)
                        q_gate = torch.clamp((sim_A_Ahat.detach() - q_min) / q_denom, min=0.0, max=1.0)
                        metric_wrong_emergency_phase = metric_wrong_emergency_phase * (
                            q_floor + (1.0 - q_floor) * q_gate
                        )
                    wrong_phase_eff = torch.maximum(wrong_phase_eff, metric_wrong_emergency_phase)

            wrong_to_c_phase_eff = torch.tensor(wrong_to_c_phase, device=metric_anon_boost.device)
            if bool(self.config.get("crypto.wrong_to_c_use_wrong_phase", False)):
                if torch.is_tensor(wrong_phase_eff):
                    wrong_to_c_phase_eff = torch.maximum(wrong_to_c_phase_eff, wrong_phase_eff)
                else:
                    wrong_to_c_phase_eff = torch.maximum(
                        wrong_to_c_phase_eff,
                        torch.tensor(wrong_phase_eff, device=metric_anon_boost.device),
                    )
            if bool(self.config.get("crypto.wrong_to_c_use_emergency", True)):
                wrong_to_c_phase_eff = torch.maximum(wrong_to_c_phase_eff, metric_wrong_emergency_phase)
            if bool(self.config.get("crypto.wrong_to_c_safe_gate", True)):


                art_low = float(self.config.get("crypto.wrong_to_c_artifact_low", 0.18))
                art_high = float(self.config.get("crypto.wrong_to_c_artifact_high", 0.42))
                art_span = max(art_high - art_low, 1e-6)
                art_gate = torch.clamp(
                    (art_high - metric_artifact_pressure.detach()) / art_span,
                    min=0.0,
                    max=1.0,
                )

                ac_safe_low = float(self.config.get("crypto.wrong_to_c_ac_safe_low", 0.34))
                ac_safe_high = float(self.config.get("crypto.wrong_to_c_ac_safe_high", 0.50))
                ac_span = max(ac_safe_high - ac_safe_low, 1e-6)
                ac_gate = torch.clamp(
                    (ac_safe_high - sim_A_C.detach()) / ac_span,
                    min=0.0,
                    max=1.0,
                )

                ahat_min = float(self.config.get("crypto.wrong_to_c_min_ahat", 0.90))
                ahat_full = float(self.config.get("crypto.wrong_to_c_full_ahat", 0.93))
                ahat_span = max(ahat_full - ahat_min, 1e-6)
                ahat_floor = min(max(float(self.config.get("crypto.wrong_to_c_ahat_gate_floor", 0.25)), 0.0), 1.0)
                ahat_gate = torch.clamp(
                    (sim_A_Ahat.detach() - ahat_min) / ahat_span,
                    min=0.0,
                    max=1.0,
                )
                ahat_gate = ahat_floor + (1.0 - ahat_floor) * ahat_gate

                metric_wrong_to_c_safe_gate = torch.clamp(art_gate * ac_gate * ahat_gate, min=0.0, max=1.0)
                wrong_to_c_phase_eff = wrong_to_c_phase_eff * metric_wrong_to_c_safe_gate
            if not wrong_to_c_enable:
                wrong_to_c_phase_eff = torch.zeros_like(wrong_to_c_phase_eff)


            enable_ac_rebound_guard = bool(self.config.get("crypto.enable_ac_rebound_guard", False))
            ac_rebound_start_step = int(self.config.get("crypto.ac_rebound_start_step", 0))
            ac_rebound_ramp_steps = int(self.config.get("crypto.ac_rebound_ramp_steps", 0))
            ac_rebound_margin = float(self.config.get("crypto.ac_rebound_margin", 0.08))
            ac_rebound_cap = float(self.config.get("crypto.ac_rebound_cap", 0.0))
            if enable_ac_rebound_guard:
                if self.global_step < ac_rebound_start_step:
                    if not self._in_eval:
                        self._ac_rebound_best = None
                    metric_ac_best = sim_A_C.detach()
                    metric_ac_rebound_phase = torch.tensor(0.0, device=sim_A_C.device)
                else:
                    if ac_rebound_ramp_steps <= 0:
                        _ac_phase = 1.0
                    else:
                        _ac_phase = float(self.global_step - ac_rebound_start_step) / float(ac_rebound_ramp_steps)
                        _ac_phase = min(max(_ac_phase, 0.0), 1.0)
                    metric_ac_rebound_phase = torch.tensor(_ac_phase, device=sim_A_C.device)

                    ac_best = self._ac_rebound_best
                    if ac_best is None:
                        ac_best = sim_A_C.detach()
                    elif torch.is_tensor(ac_best):
                        ac_best = ac_best.to(sim_A_C.device)
                    else:
                        ac_best = torch.tensor(float(ac_best), device=sim_A_C.device)
                    if not self._in_eval:
                        ac_best_obs = sim_A_C.detach()
                        if bool(self.config.get("crypto.anon_interval_enable", False)) and bool(
                            self.config.get("crypto.ac_rebound_floor_to_anon_band", True)
                        ):
                            ac_best_floor = float(
                                self.config.get(
                                    "crypto.ac_rebound_best_floor",
                                    self.config.get("crypto.anon_band_low", self.config.get("crypto.a_c_min", 0.0)),
                                )
                            )
                            ac_best_obs = torch.maximum(
                                ac_best_obs,
                                torch.tensor(ac_best_floor, device=sim_A_C.device),
                            )
                        ac_best = torch.minimum(ac_best, ac_best_obs)
                        self._ac_rebound_best = ac_best.detach()
                    metric_ac_best = ac_best.detach()

                    ac_rebound_over = torch.clamp(sim_A_C - (metric_ac_best + ac_rebound_margin), min=0.0)
                    metric_ac_rebound = ac_rebound_over.detach()
                    if ac_rebound_cap > 0:
                        loss_ac_rebound = torch.clamp(ac_rebound_over, max=ac_rebound_cap)
                    else:
                        loss_ac_rebound = ac_rebound_over
            else:
                if not self._in_eval:
                    self._ac_rebound_best = None
                metric_ac_best = sim_A_C.detach()
                metric_ac_rebound_phase = torch.tensor(0.0, device=sim_A_C.device)

            if enable_ac_rebound_guard and bool(self.config.get("crypto.ac_rebound_bridge_away", False)):


                bridge_low = float(self.config.get("crypto.ac_rebound_bridge_low", 0.025))
                bridge_high = float(self.config.get("crypto.ac_rebound_bridge_high", 0.160))
                bridge_span = max(bridge_high - bridge_low, 1e-6)
                bridge_t = torch.clamp(
                    (metric_ac_rebound.detach() - bridge_low) / bridge_span,
                    min=0.0,
                    max=1.0,
                )
                if bool(self.config.get("crypto.ac_rebound_bridge_use_phase", True)):
                    bridge_t = bridge_t * metric_ac_rebound_phase

                bridge_art_low = float(self.config.get("crypto.ac_rebound_bridge_artifact_low", 0.12))
                bridge_art_high = float(self.config.get("crypto.ac_rebound_bridge_artifact_high", 0.36))
                bridge_art_span = max(bridge_art_high - bridge_art_low, 1e-6)
                bridge_art_gate = torch.clamp(
                    (bridge_art_high - metric_artifact_pressure.detach()) / bridge_art_span,
                    min=0.0,
                    max=1.0,
                )
                bridge_ahat_min = float(self.config.get("crypto.ac_rebound_bridge_min_ahat", 0.86))
                bridge_ahat_full = float(self.config.get("crypto.ac_rebound_bridge_full_ahat", 0.92))
                bridge_ahat_span = max(bridge_ahat_full - bridge_ahat_min, 1e-6)
                bridge_ahat_floor = min(max(float(self.config.get("crypto.ac_rebound_bridge_ahat_floor", 0.25)), 0.0), 1.0)
                bridge_ahat_gate = torch.clamp(
                    (sim_A_Ahat.detach() - bridge_ahat_min) / bridge_ahat_span,
                    min=0.0,
                    max=1.0,
                )
                bridge_ahat_gate = bridge_ahat_floor + (1.0 - bridge_ahat_floor) * bridge_ahat_gate

                bridge_max = min(max(float(self.config.get("crypto.ac_rebound_bridge_max", 0.22)), 0.0), 1.0)
                bridge_floor = min(
                    max(float(self.config.get("crypto.ac_rebound_bridge_floor", 0.04)), 0.0),
                    bridge_max,
                )
                bridge_gate = torch.clamp(bridge_t * bridge_art_gate * bridge_ahat_gate, min=0.0, max=1.0)
                if bool(self.config.get("crypto.eye_shortcut_gate_ac_rebound", False)):
                    bridge_gate = bridge_gate * metric_eye_shortcut_gate.detach()
                metric_ac_rebound_bridge = torch.where(
                    bridge_gate > 0.0,
                    bridge_floor + (bridge_max - bridge_floor) * bridge_gate,
                    torch.zeros_like(bridge_gate),
                )
                away_phase_eff = torch.maximum(away_phase_eff, metric_ac_rebound_bridge)

            w_away_eff = w_away * metric_anon_boost * anon_guard * away_phase_eff
            w_cap_src_eff = w_cap_src * metric_anon_boost * anon_guard * away_phase_eff
            w_anon_hard_eff = w_anon_hard * metric_anon_boost * anon_guard * away_phase_eff
            w_anon_floor_eff = w_anon_floor * away_phase
            w_src_l1_eff = w_src_l1_away * metric_anon_boost * anon_guard * away_phase_eff
            w_away_eff = w_away_eff * metric_natural_guard
            w_cap_src_eff = w_cap_src_eff * metric_natural_guard
            w_anon_hard_eff = w_anon_hard_eff * metric_natural_guard
            w_src_l1_eff = w_src_l1_eff * metric_natural_guard
            w_away_eff = w_away_eff * metric_nonface_guard
            w_cap_src_eff = w_cap_src_eff * metric_nonface_guard
            w_anon_hard_eff = w_anon_hard_eff * metric_nonface_guard
            w_src_l1_eff = w_src_l1_eff * metric_nonface_guard
            w_away_eff = w_away_eff * metric_pair_anon_damp
            w_cap_src_eff = w_cap_src_eff * metric_pair_anon_damp
            w_anon_hard_eff = w_anon_hard_eff * metric_pair_anon_damp
            w_src_l1_eff = w_src_l1_eff * metric_pair_anon_damp
            w_away_eff = w_away_eff * metric_artifact_anon_damp
            w_cap_src_eff = w_cap_src_eff * metric_artifact_anon_damp
            w_anon_hard_eff = w_anon_hard_eff * metric_artifact_anon_damp
            w_src_l1_eff = w_src_l1_eff * metric_artifact_anon_damp
            w_ac_rebound_eff = (
                w_ac_rebound
                * metric_quality_guard
                * metric_nonface_guard
                * metric_ac_rebound_phase
            )

            if bool(self.config.get("crypto.anon_interval_enable", False)):


                band_low = float(self.config.get("crypto.anon_band_low", self.config.get("crypto.a_c_min", 0.30)))
                band_high = float(self.config.get("crypto.anon_band_high", self.config.get("crypto.a_c_max", 0.52)))
                if band_high <= band_low:
                    band_high = band_low + 1e-4
                band_span = max(band_high - band_low, 1e-6)
                metric_anon_interval_gate = torch.clamp(
                    (sim_A_C.detach() - band_low) / band_span,
                    min=0.0,
                    max=1.0,
                )

                interval_art_low = float(self.config.get("crypto.anon_interval_artifact_low", 0.22))
                interval_art_high = float(self.config.get("crypto.anon_interval_artifact_high", 0.50))
                interval_art_span = max(interval_art_high - interval_art_low, 1e-6)
                interval_art_gate = torch.clamp(
                    (interval_art_high - metric_artifact_pressure.detach()) / interval_art_span,
                    min=0.0,
                    max=1.0,
                )
                interval_min_gate = min(max(float(self.config.get("crypto.anon_interval_min_gate", 0.0)), 0.0), 1.0)
                anon_push_gate = torch.clamp(
                    interval_min_gate + (1.0 - interval_min_gate) * metric_anon_interval_gate * interval_art_gate,
                    min=0.0,
                    max=1.0,
                )
                metric_anon_interval_gate = anon_push_gate.detach()

                w_away_eff = w_away_eff * anon_push_gate
                w_cap_src_eff = w_cap_src_eff * anon_push_gate
                w_anon_hard_eff = w_anon_hard_eff * anon_push_gate
                w_src_l1_eff = w_src_l1_eff * anon_push_gate
                if bool(self.config.get("crypto.anon_interval_gate_ac_rebound", True)):
                    w_ac_rebound_eff = w_ac_rebound_eff * anon_push_gate

                floor_soft = max(float(self.config.get("crypto.anon_band_soft", 0.08)), 1e-6)
                metric_anon_floor_gate = torch.clamp(
                    (band_low - sim_A_C.detach()) / floor_soft,
                    min=0.0,
                    max=1.0,
                )
                if not bool(self.config.get("crypto.anon_floor_use_away_phase", True)):
                    if torch.is_tensor(away_phase_eff):
                        floor_phase_eff = away_phase_eff
                    else:
                        floor_phase_eff = torch.tensor(float(away_phase_eff), device=metric_anon_boost.device)
                    floor_phase_min = min(max(float(self.config.get("crypto.anon_floor_phase_min", 0.0)), 0.0), 1.0)
                    if floor_phase_min > 0.0:
                        floor_phase_eff = torch.clamp(
                            floor_phase_eff,
                            min=floor_phase_min,
                            max=1.0,
                        )
                    w_anon_floor_eff = w_anon_floor * metric_quality_guard * floor_phase_eff
                floor_boost = max(float(self.config.get("crypto.anon_floor_boost", 0.0)), 0.0)
                if floor_boost > 0.0:
                    w_anon_floor_eff = w_anon_floor_eff * (1.0 + floor_boost * metric_anon_floor_gate)

            if bool(self.config.get("crypto.anon_overshoot_clamp_enable", False)):


                overshoot_low = float(
                    self.config.get(
                        "crypto.anon_overshoot_low",
                        self.config.get("crypto.anon_band_low", self.config.get("crypto.a_c_min", 0.50)),
                    )
                )
                overshoot_full = float(self.config.get("crypto.anon_overshoot_full", overshoot_low - 0.12))
                if overshoot_full >= overshoot_low:
                    overshoot_full = overshoot_low - 1e-6
                metric_anon_overshoot_pressure = torch.clamp(
                    (overshoot_low - sim_A_C.detach()) / max(overshoot_low - overshoot_full, 1e-6),
                    min=0.0,
                    max=1.0,
                )
                overshoot_floor = min(
                    max(float(self.config.get("crypto.anon_overshoot_gate_floor", 0.02)), 0.0),
                    1.0,
                )
                metric_anon_overshoot_gate = torch.clamp(
                    overshoot_floor + (1.0 - overshoot_floor) * (1.0 - metric_anon_overshoot_pressure),
                    min=overshoot_floor,
                    max=1.0,
                )
                w_away_eff = w_away_eff * metric_anon_overshoot_gate
                w_cap_src_eff = w_cap_src_eff * metric_anon_overshoot_gate
                w_anon_hard_eff = w_anon_hard_eff * metric_anon_overshoot_gate
                w_src_l1_eff = w_src_l1_eff * metric_anon_overshoot_gate
                w_ac_rebound_eff = w_ac_rebound_eff * metric_anon_overshoot_gate

            if bool(self.config.get("crypto.identity_shortcut_gate_enable", False)):


                change_min = float(self.config.get("crypto.identity_shortcut_min_change", 0.006))
                change_full = float(self.config.get("crypto.identity_shortcut_full_change", 0.020))
                if change_full <= change_min:
                    change_full = change_min + 1e-6
                change_gate = torch.clamp(
                    (metric_region_lowfreq_change.detach() - change_min) / (change_full - change_min),
                    min=0.0,
                    max=1.0,
                )

                shortcut_art_low = float(self.config.get("crypto.identity_shortcut_artifact_low", 0.22))
                shortcut_art_high = float(self.config.get("crypto.identity_shortcut_artifact_high", 0.62))
                if shortcut_art_high <= shortcut_art_low:
                    shortcut_art_high = shortcut_art_low + 1e-6
                shortcut_art_gate = torch.clamp(
                    (shortcut_art_high - metric_artifact_pressure.detach()) / (shortcut_art_high - shortcut_art_low),
                    min=0.0,
                    max=1.0,
                )
                if bool(self.config.get("crypto.eye_shortcut_gate_identity", False)):
                    shortcut_art_gate = shortcut_art_gate * metric_eye_shortcut_gate.detach()

                shortcut_floor = min(max(float(self.config.get("crypto.identity_shortcut_gate_floor", 0.14)), 0.0), 1.0)
                metric_identity_shortcut_gate = torch.clamp(
                    shortcut_floor + (1.0 - shortcut_floor) * change_gate * shortcut_art_gate,
                    min=shortcut_floor,
                    max=1.0,
                )

                metric_identity_shortcut_gate = torch.where(
                    metric_region_cov.detach() > 1e-5,
                    metric_identity_shortcut_gate,
                    torch.ones_like(metric_identity_shortcut_gate),
                )
                w_away_eff = w_away_eff * metric_identity_shortcut_gate
                w_cap_src_eff = w_cap_src_eff * metric_identity_shortcut_gate
                w_anon_hard_eff = w_anon_hard_eff * metric_identity_shortcut_gate
                w_src_l1_eff = w_src_l1_eff * metric_identity_shortcut_gate
                if bool(self.config.get("crypto.identity_shortcut_gate_ac_rebound", True)):
                    w_ac_rebound_eff = w_ac_rebound_eff * metric_identity_shortcut_gate

            if bool(self.config.get("crypto.identity_stall_boost_enable", False)):


                stall_ac_low = float(self.config.get("crypto.identity_stall_ac_low", 0.82))
                stall_ac_high = float(self.config.get("crypto.identity_stall_ac_high", 0.95))
                if stall_ac_high <= stall_ac_low:
                    stall_ac_high = stall_ac_low + 1e-6
                stall_ac_gate = torch.clamp(
                    (sim_A_C.detach() - stall_ac_low) / (stall_ac_high - stall_ac_low),
                    min=0.0,
                    max=1.0,
                )

                stall_change_low = float(self.config.get("crypto.identity_stall_change_low", 0.012))
                stall_change_high = float(self.config.get("crypto.identity_stall_change_high", 0.030))
                if stall_change_high <= stall_change_low:
                    stall_change_high = stall_change_low + 1e-6
                stall_change_gate = torch.clamp(
                    (stall_change_high - metric_region_lowfreq_change.detach()) / (stall_change_high - stall_change_low),
                    min=0.0,
                    max=1.0,
                )

                stall_ahat_min = float(self.config.get("crypto.identity_stall_ahat_min", 0.86))
                stall_ahat_full = float(self.config.get("crypto.identity_stall_ahat_full", 0.92))
                if stall_ahat_full <= stall_ahat_min:
                    stall_ahat_full = stall_ahat_min + 1e-6
                stall_ahat_gate = torch.clamp(
                    (sim_A_Ahat.detach() - stall_ahat_min) / (stall_ahat_full - stall_ahat_min),
                    min=0.0,
                    max=1.0,
                )
                stall_ahat_floor = min(max(float(self.config.get("crypto.identity_stall_ahat_floor", 0.20)), 0.0), 1.0)
                stall_ahat_gate = stall_ahat_floor + (1.0 - stall_ahat_floor) * stall_ahat_gate

                metric_identity_stall_gate = torch.clamp(
                    stall_ac_gate * stall_change_gate * stall_ahat_gate,
                    min=0.0,
                    max=1.0,
                )

            if bool(self.config.get("crypto.pair_route_adaptive_enable", False)):


                route_start = int(self.config.get("crypto.pair_route_start_step", 0))
                route_ramp = int(self.config.get("crypto.pair_route_ramp_steps", 0))
                if self.global_step < route_start:
                    route_phase = 0.0
                elif route_ramp <= 0:
                    route_phase = 1.0
                else:
                    route_phase = float(self.global_step - route_start) / float(route_ramp)
                    route_phase = min(max(route_phase, 0.0), 1.0)
                route_phase_t = torch.tensor(route_phase, device=sim_A_C.device, dtype=sim_A_C.dtype)

                ac_low = float(self.config.get("crypto.pair_route_ac_low", 0.54))
                ac_high = float(self.config.get("crypto.pair_route_ac_high", 0.76))
                if ac_high <= ac_low:
                    ac_high = ac_low + 1e-6
                ac_need = torch.clamp((sim_A_C.detach() - ac_low) / (ac_high - ac_low), min=0.0, max=1.0)

                cb_target = float(self.config.get("crypto.pair_route_cb_target", 0.58))
                cb_span = max(float(self.config.get("crypto.pair_route_cb_span", 0.22)), 1e-6)
                cb_need = torch.clamp((cb_target - sim_C_B.detach()) / cb_span, min=0.0, max=1.0)

                visible_target = float(self.config.get("crypto.pair_route_visible_target", 0.035))
                visible_span = max(float(self.config.get("crypto.pair_route_visible_span", 0.020)), 1e-6)
                visible_need = torch.clamp(
                    (visible_target - metric_visible_direction_mag.detach()) / visible_span,
                    min=0.0,
                    max=1.0,
                )

                lowfreq_target = float(self.config.get("crypto.pair_route_lowfreq_target", 0.0))
                lowfreq_need = torch.tensor(0.0, device=sim_A_C.device, dtype=sim_A_C.dtype)
                if lowfreq_target > 0.0:
                    lowfreq_span = max(float(self.config.get("crypto.pair_route_lowfreq_span", 0.020)), 1e-6)
                    lowfreq_need = torch.clamp(
                        (lowfreq_target - metric_region_lowfreq_change.detach()) / lowfreq_span,
                        min=0.0,
                        max=1.0,
                    )

                region_target = max(float(self.config.get("crypto.pair_route_region_target", 0.0030)), 1e-6)
                region_need = torch.clamp(
                    (region_target - metric_region_identity_l1.detach()) / region_target,
                    min=0.0,
                    max=1.0,
                )

                geo_target = max(float(self.config.get("crypto.pair_route_geo_target", 0.0018)), 1e-6)
                geo_need = torch.clamp(
                    (geo_target - metric_geo_shift_enc.detach()) / geo_target,
                    min=0.0,
                    max=1.0,
                )

                structure_need = torch.zeros_like(ac_need)
                if bool(self.config.get("crypto.pair_route_structure_need_enable", False)):
                    structure_parts = []
                    fs_move_target = float(self.config.get("crypto.pair_route_feature_move_target", 0.0))
                    if fs_move_target > 0.0:
                        fs_move_span = max(float(self.config.get("crypto.pair_route_feature_move_span", 0.010)), 1e-6)
                        structure_parts.append(
                            torch.clamp(
                                (fs_move_target - metric_feature_structure_ca.detach()) / fs_move_span,
                                min=0.0,
                                max=1.0,
                            )
                        )
                    fs_cb_target = float(self.config.get("crypto.pair_route_feature_cb_target", 0.0))
                    if fs_cb_target > 0.0:
                        fs_cb_span = max(float(self.config.get("crypto.pair_route_feature_cb_span", 0.010)), 1e-6)
                        structure_parts.append(
                            torch.clamp(
                                (metric_feature_structure_cb.detach() - fs_cb_target) / fs_cb_span,
                                min=0.0,
                                max=1.0,
                            )
                        )
                    flame_ratio_target = float(self.config.get("crypto.pair_route_flame_delta_ratio_target", 0.0))
                    if flame_ratio_target > 0.0:
                        flame_ratio_span = max(
                            float(self.config.get("crypto.pair_route_flame_delta_ratio_span", 0.20)),
                            1e-6,
                        )
                        structure_parts.append(
                            torch.clamp(
                                (flame_ratio_target - metric_flame_delta_ratio.detach()) / flame_ratio_span,
                                min=0.0,
                                max=1.0,
                            )
                        )
                    if structure_parts:
                        structure_need = structure_parts[0]
                        for part in structure_parts[1:]:
                            structure_need = torch.maximum(structure_need, part)
                        if bool(self.config.get("crypto.pair_route_structure_use_feature_gate", True)):
                            gate_floor = min(
                                max(float(self.config.get("crypto.pair_route_structure_gate_floor", 0.0)), 0.0),
                                1.0,
                            )
                            structure_gate = torch.clamp(
                                gate_floor + (1.0 - gate_floor) * metric_feature_structure_gate.detach(),
                                min=gate_floor,
                                max=1.0,
                            )
                            structure_need = structure_need * structure_gate
                    metric_pair_route_structure_need = torch.clamp(structure_need, min=0.0, max=1.0)

                ahat_min = float(self.config.get("crypto.pair_route_ahat_min", 0.78))
                ahat_full = float(self.config.get("crypto.pair_route_ahat_full", 0.87))
                if ahat_full <= ahat_min:
                    ahat_full = ahat_min + 1e-6
                ahat_gate = torch.clamp((sim_A_Ahat.detach() - ahat_min) / (ahat_full - ahat_min), min=0.0, max=1.0)
                ahat_floor = min(max(float(self.config.get("crypto.pair_route_ahat_floor", 0.35)), 0.0), 1.0)
                ahat_gate = ahat_floor + (1.0 - ahat_floor) * ahat_gate

                art_low = float(self.config.get("crypto.pair_route_artifact_low", 0.18))
                art_high = float(self.config.get("crypto.pair_route_artifact_high", 0.72))
                if art_high <= art_low:
                    art_high = art_low + 1e-6
                clean_gate = torch.clamp(
                    (art_high - metric_artifact_pressure.detach()) / (art_high - art_low),
                    min=0.0,
                    max=1.0,
                )
                direct_clean_floor = min(
                    max(float(self.config.get("crypto.pair_route_direct_clean_floor", 0.08)), 0.0),
                    1.0,
                )
                carrier_clean_floor = min(
                    max(float(self.config.get("crypto.pair_route_carrier_floor", 0.42)), 0.0),
                    1.0,
                )
                metric_pair_route_clean_gate = direct_clean_floor + (1.0 - direct_clean_floor) * clean_gate
                metric_pair_route_carrier_gate = carrier_clean_floor + (1.0 - carrier_clean_floor) * clean_gate

                if bool(self.config.get("crypto.pair_route_use_cb_need", True)):
                    identity_need = torch.maximum(ac_need, cb_need)
                else:
                    identity_need = ac_need
                carrier_need = torch.maximum(
                    torch.maximum(torch.maximum(visible_need, lowfreq_need), region_need),
                    geo_need,
                )
                if bool(self.config.get("crypto.pair_route_structure_need_enable", False)):


                    structure_identity_floor = min(
                        max(float(self.config.get("crypto.pair_route_structure_identity_floor", 0.0)), 0.0),
                        1.0,
                    )
                    structure_carrier_floor = min(
                        max(float(self.config.get("crypto.pair_route_structure_carrier_floor", 0.0)), 0.0),
                        1.0,
                    )
                    identity_need = torch.maximum(
                        identity_need,
                        metric_pair_route_structure_need * structure_identity_floor,
                    )
                    carrier_need = torch.maximum(
                        carrier_need,
                        metric_pair_route_structure_need * structure_carrier_floor,
                    )
                regression_route_floor = 0.0
                if bool(self.config.get("crypto.pair_route_regression_enable", False)):
                    regress_start = int(self.config.get("crypto.pair_route_regression_start_step", 1800))
                    if self.global_step < regress_start:
                        self._pair_route_ac_best = None
                    else:
                        current_ac = sim_A_C.detach()
                        best_ac = self._pair_route_ac_best
                        if best_ac is None:
                            best_ac = current_ac
                        else:
                            best_ac = torch.minimum(best_ac.to(current_ac.device), current_ac)
                        self._pair_route_ac_best = best_ac.detach()

                        ac_good = float(self.config.get("crypto.pair_route_regression_ac_good", 0.62))
                        ac_bad = float(self.config.get("crypto.pair_route_regression_ac_bad", 0.74))
                        ac_span = max(float(self.config.get("crypto.pair_route_regression_ac_span", 0.16)), 1e-6)
                        history_ready = torch.clamp((ac_good - best_ac) / ac_span, min=0.0, max=1.0)
                        ac_back = torch.clamp((current_ac - ac_bad) / ac_span, min=0.0, max=1.0)

                        cb_bad = float(self.config.get("crypto.pair_route_regression_cb_bad", 0.24))
                        cb_span = max(float(self.config.get("crypto.pair_route_regression_cb_span", 0.20)), 1e-6)
                        cb_collapse = torch.clamp((cb_bad - sim_C_B.detach()) / cb_span, min=0.0, max=1.0)


                        historical_regress = history_ready * ac_back
                        current_regress = ac_back * cb_collapse
                        metric_pair_route_regress_gate = torch.clamp(
                            torch.maximum(historical_regress, current_regress),
                            min=0.0,
                            max=1.0,
                        )

                        regress_identity_floor = min(
                            max(float(self.config.get("crypto.pair_route_regression_identity_floor", 0.0)), 0.0),
                            1.0,
                        )
                        regress_carrier_floor = min(
                            max(float(self.config.get("crypto.pair_route_regression_carrier_floor", 0.0)), 0.0),
                            1.0,
                        )
                        regression_route_floor = min(
                            max(float(self.config.get("crypto.pair_route_regression_route_floor", 0.0)), 0.0),
                            1.0,
                        )
                        regression_carrier_gate_floor = min(
                            max(float(self.config.get("crypto.pair_route_regression_carrier_gate_floor", 0.0)), 0.0),
                            1.0,
                        )
                        identity_need = torch.maximum(
                            identity_need,
                            metric_pair_route_regress_gate * regress_identity_floor,
                        )
                        carrier_need = torch.maximum(
                            carrier_need,
                            metric_pair_route_regress_gate * regress_carrier_floor,
                        )
                        if regression_carrier_gate_floor > 0.0:
                            metric_pair_route_carrier_gate = torch.maximum(
                                metric_pair_route_carrier_gate,
                                metric_pair_route_regress_gate * regression_carrier_gate_floor,
                            )
                metric_pair_route_gate = torch.clamp(
                    route_phase_t * identity_need * carrier_need * ahat_gate,
                    min=0.0,
                    max=1.0,
                )
                if regression_route_floor > 0.0:
                    metric_pair_route_gate = torch.maximum(
                        metric_pair_route_gate,
                        torch.clamp(
                            route_phase_t
                            * ahat_gate
                            * metric_pair_route_regress_gate
                            * regression_route_floor,
                            min=0.0,
                            max=1.0,
                        ),
                    )

            if bool(self.config.get("crypto.decode_safety_gate", False)):
                ahat_floor = float(self.config.get("crypto.dec_safety_ahat_floor", 0.88))
                ahat_full = float(self.config.get("crypto.dec_safety_ahat_full", 0.94))
                ahat_span = max(ahat_full - ahat_floor, 1e-6)
                ahat_pressure = torch.clamp((ahat_full - sim_A_Ahat.detach()) / ahat_span, min=0.0, max=1.0)

                hl_start = float(self.config.get("crypto.dec_safety_highlight_start", 0.18))
                hl_full = float(self.config.get("crypto.dec_safety_highlight_full", 0.55))
                hl_span = max(hl_full - hl_start, 1e-6)
                hl_pressure = torch.clamp(
                    (metric_dec_highlight_coverage.detach() - hl_start) / hl_span,
                    min=0.0,
                    max=1.0,
                )

                metric_decode_safety = torch.maximum(ahat_pressure, hl_pressure)
                target_strength = float(self.config.get("crypto.dec_safety_target_strength", 0.85))
                target_min = min(max(float(self.config.get("crypto.dec_safety_target_min", 0.35)), 0.0), 1.0)
                metric_decode_safety_gate = torch.clamp(
                    1.0 - target_strength * metric_decode_safety,
                    min=target_min,
                    max=1.0,
                )
                recon_gain = float(self.config.get("crypto.dec_safety_recon_gain", 1.15))
                recon_max = max(float(self.config.get("crypto.dec_safety_recon_max", 2.20)), 1.0)
                metric_decode_safety_recon = torch.clamp(
                    1.0 + recon_gain * metric_decode_safety,
                    min=1.0,
                    max=recon_max,
                )

            w_cycle_eff = w_cycle * metric_recon_boost
            w_cycle_id_eff = w_cycle_id * metric_recon_boost
            w_dec_ssim_eff = w_dec_ssim * metric_recon_boost
            w_dec_lpips_eff = w_dec_lpips * metric_recon_boost
            w_dec_floor_eff = w_dec_floor * metric_recon_boost
            w_dec_core_eff = w_dec_core * metric_recon_boost
            w_dec_boundary_eff = w_dec_boundary * metric_recon_boost
            w_dec_range_eff = w_dec_range * metric_recon_boost
            w_dec_from_enc_eff = w_dec_from_enc * metric_recon_boost
            w_dec_from_enc_id_eff = w_dec_from_enc_id * metric_recon_boost
            w_latent_cycle_eff = w_latent_cycle * metric_recon_boost
            w_region_identity_budget_eff = w_region_identity_budget
            w_geo_enc_eff = w_geo_enc
            w_geo_dec_eff = w_geo_dec
            w_geo_wrong_eff = w_geo_wrong
            w_feature_structure_target_eff = w_feature_structure_target
            w_feature_structure_move_eff = w_feature_structure_move
            w_feature_structure_outline_eff = w_feature_structure_outline
            w_flame_delta_structure_eff = w_flame_delta_structure
            w_nonface_eff = w_nonface_consistency * metric_recon_boost
            w_cycle_eff = w_cycle_eff * metric_decode_safety_recon
            w_cycle_id_eff = w_cycle_id_eff * metric_decode_safety_recon
            w_dec_ssim_eff = w_dec_ssim_eff * metric_decode_safety_recon
            w_dec_lpips_eff = w_dec_lpips_eff * metric_decode_safety_recon
            w_dec_floor_eff = w_dec_floor_eff * metric_decode_safety_recon
            w_dec_core_eff = w_dec_core_eff * metric_decode_safety_recon
            w_dec_boundary_eff = w_dec_boundary_eff * metric_decode_safety_recon
            w_dec_range_eff = w_dec_range_eff * metric_decode_safety_recon
            w_latent_cycle_eff = w_latent_cycle_eff * metric_decode_safety_recon
            w_cycle_eff = w_cycle_eff * metric_natural_recon_boost
            w_cycle_id_eff = w_cycle_id_eff * metric_natural_recon_boost
            w_dec_ssim_eff = w_dec_ssim_eff * metric_natural_recon_boost
            w_dec_lpips_eff = w_dec_lpips_eff * metric_natural_recon_boost
            w_dec_floor_eff = w_dec_floor_eff * metric_natural_recon_boost
            w_dec_core_eff = w_dec_core_eff * metric_natural_recon_boost
            w_dec_boundary_eff = w_dec_boundary_eff * metric_natural_recon_boost
            w_dec_range_eff = w_dec_range_eff * metric_natural_recon_boost
            w_dec_from_enc_eff = w_dec_from_enc_eff * metric_natural_recon_boost
            w_dec_from_enc_id_eff = w_dec_from_enc_id_eff * metric_natural_recon_boost
            w_latent_cycle_eff = w_latent_cycle_eff * metric_natural_recon_boost
            w_region_identity_budget_eff = w_region_identity_budget_eff * metric_artifact_teacher_damp
            w_nonface_eff = w_nonface_eff * metric_natural_recon_boost
            w_nonface_eff = w_nonface_eff * metric_pair_nonface_damp


            if b3_enable:
                w_dec_core_eff = w_dec_core_eff * b3_dec_core_boost
                w_dec_boundary_eff = w_dec_boundary_eff * b3_dec_boundary_boost
                w_dec_ssim_eff = w_dec_ssim_eff * b3_dec_global_scale
                w_dec_lpips_eff = w_dec_lpips_eff * b3_dec_global_scale
                w_dec_floor_eff = w_dec_floor_eff * b3_dec_global_scale
                w_dec_range_eff = w_dec_range_eff * b3_dec_global_scale
                w_dec_from_enc_eff = w_dec_from_enc_eff * b3_dec_global_scale
                w_dec_from_enc_id_eff = w_dec_from_enc_id_eff * b3_dec_global_scale
                w_latent_cycle_eff = w_latent_cycle_eff * b3_dec_global_scale
            w_s3_dec_inv_res_eff = (
                w_s3_dec_inv_res
                * metric_recon_boost
                * metric_natural_recon_boost
                * s3_phase
            )
            w_s3_dec_inv_grad_eff = (
                w_s3_dec_inv_grad
                * metric_recon_boost
                * metric_natural_recon_boost
                * s3_phase
            )
            w_s3_dec_inv_ring_eff = (
                w_s3_dec_inv_ring
                * metric_recon_boost
                * metric_natural_recon_boost
                * s3_phase
            )

            w_nonface_eff = w_nonface_eff * nonface_phase_eff

            wrong_close_boost = torch.tensor(1.0, device=metric_quality_guard.device)
            if (not wrong_guard_only) and bool(self.config.get("crypto.wrong_close_boost", True)):
                wrong_c_margin = float(self.config.get("crypto.wrong_c_id_margin", 0.75))
                wrong_close_gain = float(self.config.get("crypto.wrong_close_boost_gain", 2.0))
                wrong_close_cap = float(self.config.get("crypto.wrong_close_boost_cap", 1.8))
                wrong_close = torch.clamp(sim_C_wrong.detach() - wrong_c_margin, min=0.0)
                wrong_close_boost = torch.clamp(1.0 + wrong_close_gain * wrong_close, max=wrong_close_cap)

            w_wrong_eff = w_wrong * metric_quality_guard * wrong_phase_eff
            w_wrong_id_eff = w_wrong_id * metric_quality_guard * metric_wrong_guard * wrong_phase_eff * wrong_close_boost
            w_wrong_sim_eff = w_wrong_sim * metric_quality_guard * metric_wrong_guard * wrong_phase_eff * wrong_close_boost
            w_wrong_anchor_eff = w_wrong_anchor * metric_quality_guard * metric_wrong_guard * wrong_phase_eff * wrong_close_boost
            w_wrong_sep_eff = w_wrong_sep * metric_quality_guard * metric_wrong_guard * wrong_phase_eff * wrong_close_boost
            w_wrong_feature_sep_eff = (
                w_wrong_feature_sep * metric_quality_guard * metric_wrong_guard * wrong_phase_eff * wrong_close_boost
            )
            w_wrong_c_id_eff = w_wrong_c_id * metric_quality_guard * metric_wrong_guard * wrong_phase_eff * wrong_close_boost
            w_wrong_to_c_eff = w_wrong_to_c * metric_quality_guard * metric_wrong_guard * wrong_to_c_phase_eff
            w_wrong_eff = w_wrong_eff * metric_pair_wrong_damp
            w_wrong_id_eff = w_wrong_id_eff * metric_pair_wrong_damp
            w_wrong_sim_eff = w_wrong_sim_eff * metric_pair_wrong_damp
            w_wrong_anchor_eff = w_wrong_anchor_eff * metric_pair_wrong_damp
            w_wrong_sep_eff = w_wrong_sep_eff * metric_pair_wrong_damp
            w_wrong_feature_sep_eff = w_wrong_feature_sep_eff * metric_pair_wrong_damp
            w_wrong_c_id_eff = w_wrong_c_id_eff * metric_pair_wrong_damp
            w_wrong_to_c_eff = w_wrong_to_c_eff * metric_pair_wrong_damp
            w_wrong_to_c_eff = w_wrong_to_c_eff * metric_artifact_wrong_damp
            wrong_nat_floor = float(self.config.get("crypto.wrong_natural_phase_floor", 0.35))
            wrong_nat_phase = max(wrong_phase, wrong_nat_floor)
            w_wrong_natural_eff = w_wrong_natural * metric_wrong_nat_boost * wrong_nat_phase
            w_wrong_natural_eff = w_wrong_natural_eff * metric_pair_wrong_damp
            w_wrong_natural_eff = w_wrong_natural_eff * metric_artifact_natural_boost
            if bool(self.config.get("crypto.eye_shortcut_gate_wrong", False)):
                wrong_eye_floor = min(
                    max(float(self.config.get("crypto.eye_shortcut_wrong_floor", 0.38)), 0.0),
                    1.0,
                )
                wrong_eye_gate = torch.clamp(
                    wrong_eye_floor + (1.0 - wrong_eye_floor) * metric_eye_shortcut_gate.detach(),
                    min=wrong_eye_floor,
                    max=1.0,
                )
                w_wrong_eff = w_wrong_eff * wrong_eye_gate
                w_wrong_id_eff = w_wrong_id_eff * wrong_eye_gate
                w_wrong_sim_eff = w_wrong_sim_eff * wrong_eye_gate
                w_wrong_anchor_eff = w_wrong_anchor_eff * wrong_eye_gate
                w_wrong_sep_eff = w_wrong_sep_eff * wrong_eye_gate
                w_wrong_feature_sep_eff = w_wrong_feature_sep_eff * wrong_eye_gate
                w_wrong_c_id_eff = w_wrong_c_id_eff * wrong_eye_gate
            if s1_enable:

                s1_wrong_target = float(self.config.get("crypto.s1_wrong_anti_a_target", 0.22))
                s1_wrong_slope = float(self.config.get("crypto.s1_wrong_anti_a_slope", 3.0))
                s1_wrong_cap = float(self.config.get("crypto.s1_wrong_anti_a_cap", 3.0))
                wrong_over = torch.clamp(sim_A_wrong.detach() - s1_wrong_target, min=0.0)
                metric_s1_wrong_anti_a_boost = torch.clamp(
                    1.0 + s1_wrong_slope * wrong_over,
                    min=1.0,
                    max=max(s1_wrong_cap, 1.0),
                )
                w_wrong_eff = w_wrong_eff * metric_s1_wrong_anti_a_boost
                w_wrong_id_eff = w_wrong_id_eff * metric_s1_wrong_anti_a_boost
                w_wrong_sim_eff = w_wrong_sim_eff * metric_s1_wrong_anti_a_boost
            if bool(self.config.get("crypto.identity_stall_boost_enable", False)):
                stall_wrong_boost = torch.clamp(
                    1.0
                    + max(float(self.config.get("crypto.identity_stall_wrong_boost", 0.80)), 0.0)
                    * metric_identity_stall_gate,
                    min=1.0,
                    max=max(float(self.config.get("crypto.identity_stall_wrong_boost_cap", 1.65)), 1.0),
                )
                w_wrong_eff = w_wrong_eff * stall_wrong_boost
                w_wrong_id_eff = w_wrong_id_eff * stall_wrong_boost
                w_wrong_sim_eff = w_wrong_sim_eff * stall_wrong_boost
            if bool(self.config.get("crypto.anon_overshoot_gate_wrong", False)):


                wrong_overshoot_floor = min(
                    max(float(self.config.get("crypto.anon_overshoot_wrong_floor", 0.50)), 0.0),
                    1.0,
                )
                wrong_overshoot_gate = torch.clamp(
                    wrong_overshoot_floor
                    + (1.0 - wrong_overshoot_floor) * metric_anon_overshoot_gate.detach(),
                    min=wrong_overshoot_floor,
                    max=1.0,
                )
                w_wrong_eff = w_wrong_eff * wrong_overshoot_gate
                w_wrong_id_eff = w_wrong_id_eff * wrong_overshoot_gate
                w_wrong_sim_eff = w_wrong_sim_eff * wrong_overshoot_gate
                w_wrong_anchor_eff = w_wrong_anchor_eff * wrong_overshoot_gate
                w_wrong_sep_eff = w_wrong_sep_eff * wrong_overshoot_gate
                w_wrong_feature_sep_eff = w_wrong_feature_sep_eff * wrong_overshoot_gate
                w_wrong_c_id_eff = w_wrong_c_id_eff * wrong_overshoot_gate
            if b2_enable and b2_fused_coupling_scale < 1.0:


                w_wrong_anchor_eff = w_wrong_anchor_eff * b2_fused_coupling_scale
                w_wrong_sep_eff = w_wrong_sep_eff * b2_fused_coupling_scale
                w_dec_from_enc_eff = w_dec_from_enc_eff * b2_fused_coupling_scale
                w_dec_from_enc_id_eff = w_dec_from_enc_id_eff * b2_fused_coupling_scale
            if b4_enable and b4_guard_coupling_scale < 1.0:


                w_wrong_anchor_eff = w_wrong_anchor_eff * b4_guard_coupling_scale
                w_wrong_sep_eff = w_wrong_sep_eff * b4_guard_coupling_scale
                w_dec_from_enc_eff = w_dec_from_enc_eff * b4_guard_coupling_scale
                w_dec_from_enc_id_eff = w_dec_from_enc_id_eff * b4_guard_coupling_scale
            if path_split_enable:


                path_dec_couple = float(self.config.get("crypto.path_split_dec_coupling_scale", 0.0))
                path_wrong_couple = float(self.config.get("crypto.path_split_wrong_coupling_scale", 0.0))
                path_dec_couple = min(max(path_dec_couple, 0.0), 1.0)
                path_wrong_couple = min(max(path_wrong_couple, 0.0), 1.0)
                w_dec_from_enc_eff = w_dec_from_enc_eff * path_dec_couple
                w_dec_from_enc_id_eff = w_dec_from_enc_id_eff * path_dec_couple
                w_wrong_anchor_eff = w_wrong_anchor_eff * path_wrong_couple
                w_wrong_sep_eff = w_wrong_sep_eff * path_wrong_couple
            if bool(self.config.get("crypto.wrong_security_floor_enable", False)):


                floor_start = int(self.config.get("crypto.wrong_security_floor_start_step", 0))
                if self.global_step >= floor_start:
                    sec_target = float(self.config.get("crypto.wrong_security_a_target", 0.52))
                    sec_full = float(self.config.get("crypto.wrong_security_a_full", 0.78))
                    if sec_full <= sec_target:
                        sec_full = sec_target + 1e-6
                    sec_gate = torch.clamp(
                        (sim_A_wrong.detach() - sec_target) / (sec_full - sec_target),
                        min=0.0,
                        max=1.0,
                    )
                    sec_phase_floor = min(
                        max(float(self.config.get("crypto.wrong_security_phase_floor", 0.20)), 0.0),
                        1.0,
                    )
                    sec_phase = torch.where(
                        sec_gate > 0.0,
                        sec_phase_floor + (1.0 - sec_phase_floor) * sec_gate,
                        torch.zeros_like(sec_gate),
                    )
                    if bool(self.config.get("crypto.wrong_security_eye_gate_enable", False)):
                        sec_eye_floor = min(
                            max(float(self.config.get("crypto.wrong_security_eye_gate_floor", 0.42)), 0.0),
                            1.0,
                        )
                        sec_eye_gate = torch.clamp(
                            sec_eye_floor + (1.0 - sec_eye_floor) * metric_eye_shortcut_gate.detach(),
                            min=sec_eye_floor,
                            max=1.0,
                        )
                    else:
                        sec_eye_gate = torch.ones_like(sec_phase)
                    w_wrong_eff = torch.maximum(
                        w_wrong_eff,
                        torch.as_tensor(
                            w_wrong * float(self.config.get("crypto.wrong_security_w_wrong_floor", 0.35)),
                            device=sec_phase.device,
                            dtype=sec_phase.dtype,
                        )
                        * sec_phase
                        * sec_eye_gate,
                    )
                    w_wrong_id_eff = torch.maximum(
                        w_wrong_id_eff,
                        torch.as_tensor(
                            w_wrong_id * float(self.config.get("crypto.wrong_security_w_wrong_id_floor", 0.55)),
                            device=sec_phase.device,
                            dtype=sec_phase.dtype,
                        )
                        * sec_phase
                        * sec_eye_gate,
                    )
                    w_wrong_sim_eff = torch.maximum(
                        w_wrong_sim_eff,
                        torch.as_tensor(
                            w_wrong_sim * float(self.config.get("crypto.wrong_security_w_wrong_sim_floor", 0.55)),
                            device=sec_phase.device,
                            dtype=sec_phase.dtype,
                        )
                        * sec_phase
                        * sec_eye_gate,
                    )
                    w_wrong_feature_sep_eff = torch.maximum(
                        w_wrong_feature_sep_eff,
                        torch.as_tensor(
                            w_wrong_feature_sep
                            * float(self.config.get("crypto.wrong_security_w_feature_sep_floor", 0.60)),
                            device=sec_phase.device,
                            dtype=sec_phase.dtype,
                        )
                        * sec_phase
                        * sec_eye_gate,
                    )
            direct_id_shortcut_gate = torch.tensor(1.0, device=metric_quality_guard.device)
            if bool(self.config.get("crypto.identity_shortcut_gate_direct_id", False)):


                direct_id_shortcut_gate = metric_identity_shortcut_gate

            w_mid_id_eff = (
                w_mid_id
                * metric_quality_guard
                * metric_target_guard
                * target_phase
                * metric_direct_id_phase
                * direct_id_shortcut_gate
            )
            w_feature_pixel_eff = (
                w_feature_pixel
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
            )
            w_feature_lpips_eff = (
                w_feature_lpips
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
            )
            w_region_carrier_eff = (
                w_region_id_carrier
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
            )
            w_region_luma_stat_eff = (
                w_region_luma_stat
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
            )
            w_region_grad_stat_eff = (
                w_region_grad_stat
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
            )
            w_region_lowfreq_eff = (
                w_region_lowfreq
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
            )
            w_region_source_floor_eff = (
                w_region_source_floor
                * metric_quality_guard
                * metric_natural_guard
                * target_phase
            )
            w_identity_direction_eff = (
                w_identity_direction
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
            )
            w_visible_direction_eff = (
                w_visible_direction
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
            )
            if bool(self.config.get("crypto.identity_stall_boost_enable", False)):
                stall_region_boost = torch.clamp(
                    1.0
                    + max(float(self.config.get("crypto.identity_stall_region_boost", 0.90)), 0.0)
                    * metric_identity_stall_gate,
                    min=1.0,
                    max=max(float(self.config.get("crypto.identity_stall_region_boost_cap", 1.85)), 1.0),
                )
                stall_source_boost = torch.clamp(
                    1.0
                    + max(float(self.config.get("crypto.identity_stall_source_floor_boost", 0.70)), 0.0)
                    * metric_identity_stall_gate,
                    min=1.0,
                    max=max(float(self.config.get("crypto.identity_stall_source_floor_boost_cap", 1.65)), 1.0),
                )
                w_region_carrier_eff = w_region_carrier_eff * stall_region_boost
                w_region_luma_stat_eff = w_region_luma_stat_eff * stall_region_boost
                w_region_grad_stat_eff = w_region_grad_stat_eff * stall_region_boost
                w_region_lowfreq_eff = w_region_lowfreq_eff * stall_region_boost
                w_region_source_floor_eff = w_region_source_floor_eff * stall_source_boost
                w_identity_direction_eff = w_identity_direction_eff * stall_region_boost
                w_visible_direction_eff = w_visible_direction_eff * stall_region_boost
            w_eye_luma_eff = (
                w_eye_luma
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
            )
            w_eye_spec_eff = (
                w_eye_spec
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
            )
            w_eye_smooth_eff = (
                w_eye_smooth
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
            )
            w_oral_luma_eff = (
                w_oral_luma
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
                * s4_phase
            )
            w_oral_spec_eff = (
                w_oral_spec
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
                * s4_phase
            )
            w_oral_smooth_eff = (
                w_oral_smooth
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
                * s4_phase
            )
            w_oral_darkshift_eff = (
                w_oral_darkshift
                * metric_quality_guard
                * metric_target_guard
                * metric_natural_guard
                * target_phase
                * s4_phase
            )
            w_id_balance_eff = (
                w_id_balance
                * metric_quality_guard
                * metric_target_guard
                * target_phase
                * metric_direct_id_phase
                * direct_id_shortcut_gate
            )
            w_teacher_avoid_eff = w_teacher_avoid * metric_target_avoid_boost * metric_natural_guard
            w_cap_B_eff = w_cap_B * metric_target_avoid_boost * metric_direct_id_phase * direct_id_shortcut_gate
            w_pixel_eff = w_pixel * target_phase
            w_id_eff = w_id * target_phase * metric_direct_id_phase * direct_id_shortcut_gate
            w_lpips_eff = w_lpips * target_phase
            w_style_eff = w_style * target_phase
            if bool(self.config.get("crypto.anon_overshoot_gate_direct_id", False)):


                direct_overshoot_floor = min(
                    max(float(self.config.get("crypto.anon_overshoot_direct_floor", 0.10)), 0.0),
                    1.0,
                )
                direct_overshoot_gate = torch.clamp(
                    direct_overshoot_floor
                    + (1.0 - direct_overshoot_floor) * metric_anon_overshoot_gate.detach(),
                    min=direct_overshoot_floor,
                    max=1.0,
                )
                w_mid_id_eff = w_mid_id_eff * direct_overshoot_gate
                w_id_balance_eff = w_id_balance_eff * direct_overshoot_gate
                w_cap_B_eff = w_cap_B_eff * direct_overshoot_gate
                w_id_eff = w_id_eff * direct_overshoot_gate
            w_skin_tone_eff = w_skin_tone * target_phase * metric_target_guard * metric_natural_recon_boost
            chroma_phase = target_phase
            if bool(self.config.get("crypto.chroma_anchor_always_on", True)):
                chroma_phase = max(float(target_phase), float(self.config.get("crypto.chroma_anchor_phase_floor", 0.55)))
            dec_chroma_phase = target_phase
            if bool(self.config.get("crypto.dec_chroma_anchor_always_on", True)):
                dec_chroma_phase = max(
                    float(target_phase),
                    float(self.config.get("crypto.dec_chroma_anchor_phase_floor", self.config.get("crypto.chroma_anchor_phase_floor", 0.55))),
                )
            wrong_chroma_phase = wrong_to_c_phase
            if bool(self.config.get("crypto.wrong_chroma_anchor_always_on", True)):
                wrong_chroma_phase = max(
                    float(wrong_to_c_phase),
                    float(self.config.get("crypto.wrong_chroma_anchor_phase_floor", 0.35)),
                )
            w_chroma_anchor_eff = w_chroma_anchor * chroma_phase * metric_natural_recon_boost
            w_dec_chroma_anchor_eff = w_dec_chroma_anchor * dec_chroma_phase * metric_natural_recon_boost
            w_wrong_chroma_anchor_eff = w_wrong_chroma_anchor * wrong_chroma_phase * metric_natural_recon_boost
            red_phase = target_phase
            if bool(self.config.get("crypto.red_balance_always_on", False)):
                red_phase = max(float(target_phase), float(self.config.get("crypto.red_balance_phase_floor", 0.35)))
            w_red_balance_eff = w_red_balance * red_phase * metric_target_guard * metric_natural_recon_boost
            highlight_phase = target_phase
            if bool(self.config.get("crypto.highlight_always_on", True)):
                highlight_phase = max(float(target_phase), float(self.config.get("crypto.highlight_phase_floor", 0.35)))
            w_highlight_eff = w_highlight * highlight_phase * metric_target_guard * metric_natural_recon_boost
            dec_highlight_phase = target_phase
            if bool(self.config.get("crypto.dec_highlight_always_on", True)):
                dec_highlight_phase = max(
                    float(target_phase),
                    float(self.config.get("crypto.dec_highlight_phase_floor", self.config.get("crypto.highlight_phase_floor", 0.35))),
                )
            wrong_highlight_phase = target_phase
            if bool(self.config.get("crypto.wrong_highlight_always_on", True)):
                wrong_highlight_phase = max(
                    float(target_phase),
                    float(self.config.get("crypto.wrong_highlight_phase_floor", self.config.get("crypto.highlight_phase_floor", 0.35))),
                )
            w_dec_highlight_eff = w_dec_highlight * dec_highlight_phase * metric_natural_recon_boost
            w_wrong_highlight_eff = w_wrong_highlight * wrong_highlight_phase * metric_natural_recon_boost
            color_outlier_phase = target_phase
            if bool(self.config.get("crypto.color_outlier_always_on", True)):
                color_outlier_phase = max(
                    float(target_phase),
                    float(self.config.get("crypto.color_outlier_phase_floor", 0.55)),
                )
            w_color_outlier_eff = w_color_outlier * color_outlier_phase * metric_natural_recon_boost
            patch_artifact_phase = target_phase
            if bool(self.config.get("crypto.patch_artifact_always_on", True)):
                patch_artifact_phase = max(
                    float(target_phase),
                    float(self.config.get("crypto.patch_artifact_phase_floor", 0.60)),
                )
            w_patch_artifact_eff = w_patch_artifact * patch_artifact_phase * metric_natural_recon_boost
            struct_artifact_phase = target_phase
            if bool(self.config.get("crypto.struct_artifact_always_on", True)):
                struct_artifact_phase = max(
                    float(target_phase),
                    float(self.config.get("crypto.struct_artifact_phase_floor", 0.55)),
                )
            w_struct_artifact_eff = w_struct_artifact * struct_artifact_phase * metric_natural_recon_boost
            id_clean_phase = target_phase
            if bool(self.config.get("crypto.id_clean_guard_always_on", True)):
                id_clean_phase = max(
                    float(target_phase),
                    float(self.config.get("crypto.id_clean_guard_phase_floor", 0.55)),
                )
            w_id_clean_guard_eff = (
                w_id_clean_guard
                * id_clean_phase
                * metric_quality_guard
                * metric_natural_recon_boost
            )


            w_mid_id_eff = w_mid_id_eff * metric_nonface_guard
            w_feature_pixel_eff = w_feature_pixel_eff * metric_nonface_guard
            w_feature_lpips_eff = w_feature_lpips_eff * metric_nonface_guard
            w_region_carrier_eff = w_region_carrier_eff * metric_nonface_guard
            w_region_luma_stat_eff = w_region_luma_stat_eff * metric_nonface_guard
            w_region_grad_stat_eff = w_region_grad_stat_eff * metric_nonface_guard
            w_region_lowfreq_eff = w_region_lowfreq_eff * metric_nonface_guard
            w_region_source_floor_eff = w_region_source_floor_eff * metric_nonface_guard
            w_visible_direction_eff = w_visible_direction_eff * metric_nonface_guard
            w_eye_luma_eff = w_eye_luma_eff * metric_nonface_guard
            w_eye_spec_eff = w_eye_spec_eff * metric_nonface_guard
            w_eye_smooth_eff = w_eye_smooth_eff * metric_nonface_guard
            w_oral_luma_eff = w_oral_luma_eff * metric_nonface_guard
            w_oral_spec_eff = w_oral_spec_eff * metric_nonface_guard
            w_oral_smooth_eff = w_oral_smooth_eff * metric_nonface_guard
            w_oral_darkshift_eff = w_oral_darkshift_eff * metric_nonface_guard
            w_id_balance_eff = w_id_balance_eff * metric_nonface_guard
            w_pixel_eff = w_pixel_eff * metric_nonface_guard
            w_id_eff = w_id_eff * metric_nonface_guard
            w_lpips_eff = w_lpips_eff * metric_nonface_guard
            w_style_eff = w_style_eff * metric_nonface_guard
            w_chroma_anchor_eff = w_chroma_anchor_eff * metric_nonface_guard
            w_dec_chroma_anchor_eff = w_dec_chroma_anchor_eff * metric_nonface_guard
            w_wrong_chroma_anchor_eff = w_wrong_chroma_anchor_eff * metric_nonface_guard
            w_red_balance_eff = w_red_balance_eff * metric_nonface_guard
            w_highlight_eff = w_highlight_eff * metric_nonface_guard
            w_dec_highlight_eff = w_dec_highlight_eff * metric_nonface_guard
            w_wrong_highlight_eff = w_wrong_highlight_eff * metric_nonface_guard
            w_color_outlier_eff = w_color_outlier_eff * metric_nonface_guard
            w_patch_artifact_eff = w_patch_artifact_eff * metric_nonface_guard
            w_struct_artifact_eff = w_struct_artifact_eff * metric_nonface_guard
            w_id_clean_guard_eff = w_id_clean_guard_eff * metric_nonface_guard
            w_mid_id_eff = w_mid_id_eff * metric_pair_teacher_boost
            w_feature_pixel_eff = w_feature_pixel_eff * metric_pair_teacher_boost
            w_feature_lpips_eff = w_feature_lpips_eff * metric_pair_teacher_boost
            w_region_carrier_eff = w_region_carrier_eff * metric_pair_teacher_boost
            w_region_luma_stat_eff = w_region_luma_stat_eff * metric_pair_teacher_boost
            w_region_grad_stat_eff = w_region_grad_stat_eff * metric_pair_teacher_boost
            w_region_lowfreq_eff = w_region_lowfreq_eff * metric_pair_teacher_boost
            w_region_source_floor_eff = w_region_source_floor_eff * metric_pair_teacher_boost
            w_visible_direction_eff = w_visible_direction_eff * metric_pair_teacher_boost
            w_id_balance_eff = w_id_balance_eff * metric_pair_teacher_boost
            if bool(self.config.get("crypto.pair_teacher_boost_target_terms", False)):
                target_boost = torch.clamp(
                    metric_pair_teacher_boost,
                    max=float(self.config.get("crypto.pair_teacher_target_boost_cap", 1.30)),
                )
                if bool(self.config.get("crypto.teacher_target_quality_guard", True)):
                    target_boost = 1.0 + (target_boost - 1.0) * metric_quality_guard
                w_id_eff = w_id_eff * target_boost
                w_cap_B_eff = w_cap_B_eff * target_boost
            if bool(self.config.get("crypto.decode_safety_gate", False)):


                metric_region_decode_gate = metric_decode_safety_gate
                if bool(self.config.get("crypto.identity_stall_boost_enable", False)):
                    region_relax = min(
                        max(float(self.config.get("crypto.identity_stall_decode_relax", 0.55)), 0.0),
                        1.0,
                    )
                    metric_region_decode_gate = torch.clamp(
                        metric_decode_safety_gate
                        + region_relax * metric_identity_stall_gate * (1.0 - metric_decode_safety_gate),
                        min=0.0,
                        max=1.0,
                    )
                region_decode_min = min(max(float(self.config.get("crypto.region_decode_gate_min", 0.0)), 0.0), 1.0)
                if region_decode_min > 0.0:
                    min_gate = torch.full_like(metric_region_decode_gate, region_decode_min)
                    if bool(self.config.get("crypto.identity_stall_boost_enable", False)):
                        stall_region_min = min(
                            max(float(self.config.get("crypto.identity_stall_region_decode_min", region_decode_min)), 0.0),
                            1.0,
                        )
                        if stall_region_min > region_decode_min:
                            min_gate = min_gate + (stall_region_min - region_decode_min) * metric_identity_stall_gate
                    metric_region_decode_gate = torch.clamp(
                        torch.maximum(metric_region_decode_gate, min_gate),
                        min=0.0,
                        max=1.0,
                    )
                w_mid_id_eff = w_mid_id_eff * metric_decode_safety_gate
                w_feature_pixel_eff = w_feature_pixel_eff * metric_decode_safety_gate
                w_feature_lpips_eff = w_feature_lpips_eff * metric_decode_safety_gate
                w_region_carrier_eff = w_region_carrier_eff * metric_region_decode_gate
                w_region_luma_stat_eff = w_region_luma_stat_eff * metric_region_decode_gate
                w_region_grad_stat_eff = w_region_grad_stat_eff * metric_region_decode_gate
                w_region_lowfreq_eff = w_region_lowfreq_eff * metric_region_decode_gate
                w_region_source_floor_eff = w_region_source_floor_eff * metric_region_decode_gate
                w_identity_direction_eff = w_identity_direction_eff * metric_region_decode_gate
                w_visible_direction_eff = w_visible_direction_eff * metric_region_decode_gate
                w_feature_structure_target_eff = w_feature_structure_target_eff * metric_region_decode_gate
                w_feature_structure_move_eff = w_feature_structure_move_eff * metric_region_decode_gate
                w_feature_structure_outline_eff = w_feature_structure_outline_eff * metric_region_decode_gate
                w_flame_delta_structure_eff = w_flame_delta_structure_eff * metric_region_decode_gate
                w_id_balance_eff = w_id_balance_eff * metric_decode_safety_gate
                w_pixel_eff = w_pixel_eff * metric_decode_safety_gate
                w_id_eff = w_id_eff * metric_decode_safety_gate
                w_lpips_eff = w_lpips_eff * metric_decode_safety_gate
                w_style_eff = w_style_eff * metric_decode_safety_gate
                w_cap_B_eff = w_cap_B_eff * metric_decode_safety_gate


            w_mid_id_eff = w_mid_id_eff * metric_artifact_teacher_damp
            w_feature_pixel_eff = w_feature_pixel_eff * metric_artifact_teacher_damp
            w_feature_lpips_eff = w_feature_lpips_eff * metric_artifact_teacher_damp
            region_artifact_damp = metric_artifact_teacher_damp
            if bool(self.config.get("crypto.region_carrier_artifact_damp_floor_enable", True)):
                region_floor = min(max(float(self.config.get("crypto.region_carrier_artifact_damp_min", 0.52)), 0.0), 1.0)
                region_artifact_damp = torch.clamp(region_artifact_damp, min=region_floor, max=1.0)
            if bool(self.config.get("crypto.identity_stall_boost_enable", False)):
                artifact_relax = min(
                    max(float(self.config.get("crypto.identity_stall_artifact_relax", 0.45)), 0.0),
                    1.0,
                )
                region_artifact_damp = torch.clamp(
                    region_artifact_damp
                    + artifact_relax * metric_identity_stall_gate * (1.0 - region_artifact_damp),
                    min=0.0,
                    max=1.0,
                )
            metric_region_carrier_gate = region_artifact_damp.detach()
            w_region_carrier_eff = w_region_carrier_eff * region_artifact_damp
            w_region_luma_stat_eff = w_region_luma_stat_eff * region_artifact_damp
            w_region_grad_stat_eff = w_region_grad_stat_eff * region_artifact_damp
            w_region_lowfreq_eff = w_region_lowfreq_eff * region_artifact_damp
            w_region_source_floor_eff = w_region_source_floor_eff * region_artifact_damp
            w_visible_direction_eff = w_visible_direction_eff * region_artifact_damp
            w_feature_structure_target_eff = w_feature_structure_target_eff * region_artifact_damp
            w_feature_structure_move_eff = w_feature_structure_move_eff * region_artifact_damp
            w_flame_delta_structure_eff = w_flame_delta_structure_eff * region_artifact_damp
            w_feature_structure_outline_eff = w_feature_structure_outline_eff * torch.clamp(
                region_artifact_damp,
                min=0.75,
                max=1.0,
            )
            direction_artifact_damp = region_artifact_damp
            direction_floor = min(
                max(float(self.config.get("crypto.identity_direction_artifact_damp_min", 0.0)), 0.0),
                1.0,
            )
            if direction_floor > 0.0:
                direction_artifact_damp = torch.clamp(direction_artifact_damp, min=direction_floor, max=1.0)
            if bool(self.config.get("crypto.identity_direction_eye_gate", True)):
                direction_eye_floor = min(
                    max(float(self.config.get("crypto.identity_direction_eye_gate_floor", 0.35)), 0.0),
                    1.0,
                )
                direction_eye_gate = torch.clamp(
                    direction_eye_floor + (1.0 - direction_eye_floor) * metric_eye_shortcut_gate.detach(),
                    min=direction_eye_floor,
                    max=1.0,
                )
                direction_artifact_damp = direction_artifact_damp * direction_eye_gate
            w_identity_direction_eff = w_identity_direction_eff * direction_artifact_damp
            w_id_balance_eff = w_id_balance_eff * metric_artifact_teacher_damp
            w_pixel_eff = w_pixel_eff * metric_artifact_teacher_damp
            w_id_eff = w_id_eff * metric_artifact_teacher_damp
            w_lpips_eff = w_lpips_eff * metric_artifact_teacher_damp
            w_style_eff = w_style_eff * metric_artifact_teacher_damp
            w_cap_B_eff = w_cap_B_eff * metric_artifact_teacher_damp
            if bool(self.config.get("crypto.pair_route_adaptive_enable", False)):
                route_direct_clean_gate = metric_pair_route_clean_gate.detach()
                route_carrier_gate = metric_pair_route_carrier_gate.detach()
                route_gate = metric_pair_route_gate.detach()
                route_clean_pressure = route_gate * route_carrier_gate

                route_region_boost = torch.clamp(
                    1.0 + max(float(self.config.get("crypto.pair_route_region_gain", 0.0)), 0.0) * route_clean_pressure,
                    min=1.0,
                    max=max(float(self.config.get("crypto.pair_route_region_cap", 1.0)), 1.0),
                )
                route_budget_boost = torch.clamp(
                    1.0 + max(float(self.config.get("crypto.pair_route_budget_gain", 0.0)), 0.0) * route_clean_pressure,
                    min=1.0,
                    max=max(float(self.config.get("crypto.pair_route_budget_cap", 1.0)), 1.0),
                )
                route_geo_boost = torch.clamp(
                    1.0 + max(float(self.config.get("crypto.pair_route_geo_gain", 0.0)), 0.0) * route_clean_pressure,
                    min=1.0,
                    max=max(float(self.config.get("crypto.pair_route_geo_cap", 1.0)), 1.0),
                )

                w_region_carrier_eff = w_region_carrier_eff * route_region_boost
                w_region_luma_stat_eff = w_region_luma_stat_eff * route_region_boost
                w_region_grad_stat_eff = w_region_grad_stat_eff * route_region_boost
                w_region_lowfreq_eff = w_region_lowfreq_eff * route_region_boost
                w_region_source_floor_eff = w_region_source_floor_eff * route_region_boost
                w_identity_direction_eff = w_identity_direction_eff * route_region_boost
                w_visible_direction_eff = w_visible_direction_eff * route_region_boost
                w_region_identity_budget_eff = w_region_identity_budget_eff * route_budget_boost
                w_geo_enc_eff = w_geo_enc_eff * route_geo_boost
                w_feature_structure_target_eff = w_feature_structure_target_eff * route_geo_boost
                w_feature_structure_move_eff = w_feature_structure_move_eff * route_geo_boost
                w_flame_delta_structure_eff = w_flame_delta_structure_eff * route_geo_boost


                dirty_route_pressure = route_gate * (1.0 - route_direct_clean_gate)
                direct_damp = torch.clamp(
                    1.0
                    - max(float(self.config.get("crypto.pair_route_direct_damp_gain", 0.0)), 0.0)
                    * dirty_route_pressure,
                    min=min(max(float(self.config.get("crypto.pair_route_direct_damp_min", 0.55)), 0.0), 1.0),
                    max=1.0,
                )
                w_mid_id_eff = w_mid_id_eff * direct_damp
                w_id_balance_eff = w_id_balance_eff * direct_damp
                w_id_eff = w_id_eff * direct_damp
                w_cap_B_eff = w_cap_B_eff * direct_damp
            w_skin_tone_eff = w_skin_tone_eff * metric_pair_natural_boost
            w_chroma_anchor_eff = w_chroma_anchor_eff * metric_pair_natural_boost
            w_dec_chroma_anchor_eff = w_dec_chroma_anchor_eff * metric_pair_natural_boost
            w_wrong_chroma_anchor_eff = w_wrong_chroma_anchor_eff * metric_pair_natural_boost
            w_red_balance_eff = w_red_balance_eff * metric_pair_natural_boost
            w_highlight_eff = w_highlight_eff * metric_pair_natural_boost
            w_dec_highlight_eff = w_dec_highlight_eff * metric_pair_natural_boost
            w_wrong_highlight_eff = w_wrong_highlight_eff * metric_pair_natural_boost
            w_color_outlier_eff = w_color_outlier_eff * metric_pair_natural_boost
            w_patch_artifact_eff = w_patch_artifact_eff * metric_pair_natural_boost
            w_struct_artifact_eff = w_struct_artifact_eff * metric_pair_natural_boost
            w_id_clean_guard_eff = w_id_clean_guard_eff * metric_pair_natural_boost
            w_eye_luma_eff = w_eye_luma_eff * metric_pair_natural_boost
            w_eye_spec_eff = w_eye_spec_eff * metric_pair_natural_boost
            w_eye_smooth_eff = w_eye_smooth_eff * metric_pair_natural_boost
            w_oral_luma_eff = w_oral_luma_eff * metric_pair_natural_boost
            w_oral_spec_eff = w_oral_spec_eff * metric_pair_natural_boost
            w_oral_smooth_eff = w_oral_smooth_eff * metric_pair_natural_boost
            w_oral_darkshift_eff = w_oral_darkshift_eff * metric_pair_natural_boost
            w_boundary_eff = w_boundary * metric_nonface_guard * metric_pair_natural_boost
            w_spot_eff = w_spot * metric_nonface_guard * metric_pair_natural_boost
            w_skin_tone_eff = w_skin_tone_eff * metric_artifact_natural_boost
            w_chroma_anchor_eff = w_chroma_anchor_eff * metric_artifact_natural_boost
            w_dec_chroma_anchor_eff = w_dec_chroma_anchor_eff * metric_artifact_natural_boost
            w_wrong_chroma_anchor_eff = w_wrong_chroma_anchor_eff * metric_artifact_natural_boost
            w_red_balance_eff = w_red_balance_eff * metric_artifact_natural_boost
            w_highlight_eff = w_highlight_eff * metric_artifact_natural_boost
            w_dec_highlight_eff = w_dec_highlight_eff * metric_artifact_natural_boost
            w_wrong_highlight_eff = w_wrong_highlight_eff * metric_artifact_natural_boost
            w_color_outlier_eff = w_color_outlier_eff * metric_artifact_natural_boost
            w_patch_artifact_eff = w_patch_artifact_eff * metric_artifact_natural_boost
            w_struct_artifact_eff = w_struct_artifact_eff * metric_artifact_natural_boost
            w_id_clean_guard_eff = w_id_clean_guard_eff * metric_artifact_natural_boost
            w_eye_luma_eff = w_eye_luma_eff * metric_artifact_natural_boost
            w_eye_spec_eff = w_eye_spec_eff * metric_artifact_natural_boost
            w_eye_smooth_eff = w_eye_smooth_eff * metric_artifact_natural_boost
            w_oral_luma_eff = w_oral_luma_eff * metric_artifact_natural_boost
            w_oral_spec_eff = w_oral_spec_eff * metric_artifact_natural_boost
            w_oral_smooth_eff = w_oral_smooth_eff * metric_artifact_natural_boost
            w_oral_darkshift_eff = w_oral_darkshift_eff * metric_artifact_natural_boost
            w_boundary_eff = w_boundary_eff * metric_artifact_natural_boost
            w_spot_eff = w_spot_eff * metric_artifact_natural_boost

            loss = w_cycle_eff * loss_cycle_img +\
                   w_pixel_eff * loss_target_pixel +\
                   w_id_eff * loss_target_id +\
                   w_lpips_eff * loss_lpips +\
                   w_away_eff * loss_away +\
                   w_cycle_id_eff * loss_cycle_id +\
                   w_wrong_eff * loss_wrong_key +\
                   w_wrong_id_eff * loss_wrong_id +\
                   w_wrong_sim_eff * loss_wrong_sim +\
                   w_wrong_anchor_eff * loss_wrong_anchor +\
                   w_wrong_sep_eff * loss_wrong_sep +\
                   w_wrong_feature_sep_eff * loss_wrong_feature_sep +\
                   w_wrong_c_id_eff * loss_wrong_c_id +\
                   w_wrong_to_c_eff * loss_wrong_to_c +\
                   w_wrong_natural_eff * loss_wrong_natural +\
                   w_spot_eff * loss_spot +\
                   w_anon_hard_eff * loss_anon_hard +\
                   w_anon_floor_eff * loss_anon_floor +\
                   w_ac_rebound_eff * loss_ac_rebound +\
                   w_mid_id_eff * loss_mid_id +\
                   w_style_eff * loss_style +\
                   w_feature_pixel_eff * loss_feature_pixel +\
                   w_feature_lpips_eff * loss_feature_lpips +\
                   w_region_carrier_eff * loss_region_carrier +\
                   w_region_luma_stat_eff * loss_region_luma_stat +\
                   w_region_grad_stat_eff * loss_region_grad_stat +\
                   w_region_lowfreq_eff * loss_region_lowfreq +\
                   w_region_source_floor_eff * loss_region_source_floor +\
                   w_identity_direction_eff * loss_identity_direction +\
                   w_visible_direction_eff * loss_visible_direction +\
                   w_id_balance_eff * loss_id_balance +\
                   w_skin_tone_eff * loss_skin_tone +\
                   w_chroma_anchor_eff * loss_chroma_anchor +\
                   w_dec_chroma_anchor_eff * loss_dec_chroma_anchor +\
                   w_wrong_chroma_anchor_eff * loss_wrong_chroma_anchor +\
                   w_red_balance_eff * loss_red_balance +\
                   w_highlight_eff * loss_highlight +\
                   w_dec_highlight_eff * loss_dec_highlight +\
                   w_wrong_highlight_eff * loss_wrong_highlight +\
                   w_color_outlier_eff * loss_color_outlier +\
                   w_patch_artifact_eff * loss_patch_artifact +\
                   w_struct_artifact_eff * loss_struct_artifact +\
                   w_id_clean_guard_eff * loss_id_clean_guard +\
                   w_eye_luma_eff * loss_eye_luma +\
                   w_eye_spec_eff * loss_eye_spec +\
                   w_eye_smooth_eff * loss_eye_smooth +\
                   w_oral_luma_eff * loss_oral_luma +\
                   w_oral_spec_eff * loss_oral_spec +\
                   w_oral_smooth_eff * loss_oral_smooth +\
                   w_oral_darkshift_eff * loss_oral_darkshift +\
                   w_teacher_avoid_eff * loss_teacher_avoid +\
                   w_tv * loss_tv +\
                   w_boundary_eff * loss_boundary +\
                   w_boundary_eff * loss_boundary_teacher +\
                   w_nonface_eff * loss_nonface_consistency +\
                   w_enc_range * loss_enc_range +\
                   w_grad * loss_grad +\
                   w_cap_src_eff * loss_cap_src +\
                   w_cap_B_eff * loss_cap_B +\
                   w_dec_ssim_eff * loss_dec_ssim +\
                   w_dec_lpips_eff * loss_dec_lpips +\
                   w_dec_floor_eff * loss_dec_floor +\
                   w_dec_core_eff * loss_dec_core +\
                   w_dec_boundary_eff * loss_dec_boundary +\
                   w_dec_range_eff * loss_dec_range +\
                   w_dec_from_enc_eff * loss_dec_from_enc +\
                   w_dec_from_enc_id_eff * loss_dec_from_enc_id +\
                   w_latent_cycle_eff * loss_latent_cycle +\
                   w_region_identity_budget_eff * loss_region_identity_budget +\
                   w_s3_dec_inv_res_eff * loss_s3_dec_inv_res +\
                   w_s3_dec_inv_grad_eff * loss_s3_dec_inv_grad +\
                   w_s3_dec_inv_ring_eff * loss_s3_dec_inv_ring +\
                   w_geo_enc_eff * loss_geo_enc +\
                   w_geo_dec_eff * loss_geo_dec +\
                   w_geo_wrong_eff * loss_geo_wrong +\
                   w_feature_structure_target_eff * loss_feature_structure_target +\
                   w_feature_structure_move_eff * loss_feature_structure_move +\
                   w_feature_structure_outline_eff * loss_feature_structure_outline +\
                   w_flame_delta_structure_eff * loss_flame_delta_structure +\
                   w_src_l1_eff * loss_src_l1_away +\
                   w_key_margin * loss_key_margin +\
                   w_key_orth * loss_key_orth +\
                   w_key_entropy * loss_key_entropy


            if bool(self.config.get("crypto.export_loss_routed_c_final", True)):
                enc_out["render_crypto_final"] = torch.clamp(img_C_final.detach(), 0.0, 1.0)


            loss_dict["loss_crypto/cycle"] = loss_cycle_img
            loss_dict["loss_crypto/target_pixel"] = loss_target_pixel
            loss_dict["loss_crypto/target_id"] = loss_target_id
            loss_dict["loss_crypto/away"] = loss_away
            loss_dict["loss_crypto/cycle_id"] = loss_cycle_id
            loss_dict["loss_crypto/wrong_key"] = loss_wrong_key
            loss_dict["loss_crypto/wrong_id"] = loss_wrong_id
            loss_dict["loss_crypto/wrong_sim"] = loss_wrong_sim
            loss_dict["loss_crypto/wrong_anchor"] = loss_wrong_anchor
            loss_dict["loss_crypto/wrong_sep"] = loss_wrong_sep
            loss_dict["loss_crypto/wrong_feature_sep"] = loss_wrong_feature_sep
            loss_dict["loss_crypto/wrong_c_id"] = loss_wrong_c_id
            loss_dict["loss_crypto/wrong_to_c"] = loss_wrong_to_c
            loss_dict["loss_crypto/wrong_natural"] = loss_wrong_natural
            loss_dict["loss_crypto/spot"] = loss_spot
            loss_dict["loss_crypto/anon_hard"] = loss_anon_hard
            loss_dict["loss_crypto/anon_floor"] = loss_anon_floor
            loss_dict["loss_crypto/ac_rebound"] = loss_ac_rebound
            loss_dict["loss_crypto/mid_id"] = loss_mid_id
            loss_dict["loss_crypto/style"] = loss_style
            loss_dict["loss_crypto/feature_pixel"] = loss_feature_pixel
            loss_dict["loss_crypto/feature_lpips"] = loss_feature_lpips
            loss_dict["loss_crypto/region_carrier"] = loss_region_carrier
            loss_dict["loss_crypto/region_luma_stat"] = loss_region_luma_stat
            loss_dict["loss_crypto/region_grad_stat"] = loss_region_grad_stat
            loss_dict["loss_crypto/region_lowfreq"] = loss_region_lowfreq
            loss_dict["loss_crypto/region_source_floor"] = loss_region_source_floor
            loss_dict["loss_crypto/eye_luma"] = loss_eye_luma
            loss_dict["loss_crypto/eye_spec"] = loss_eye_spec
            loss_dict["loss_crypto/eye_smooth"] = loss_eye_smooth
            loss_dict["loss_crypto/oral_luma"] = loss_oral_luma
            loss_dict["loss_crypto/oral_spec"] = loss_oral_spec
            loss_dict["loss_crypto/oral_smooth"] = loss_oral_smooth
            loss_dict["loss_crypto/oral_darkshift"] = loss_oral_darkshift
            loss_dict["loss_crypto/id_balance"] = loss_id_balance
            loss_dict["loss_crypto/skin_tone"] = loss_skin_tone
            loss_dict["loss_crypto/chroma_anchor"] = loss_chroma_anchor
            loss_dict["loss_crypto/dec_chroma_anchor"] = loss_dec_chroma_anchor
            loss_dict["loss_crypto/wrong_chroma_anchor"] = loss_wrong_chroma_anchor
            loss_dict["loss_crypto/red_balance"] = loss_red_balance
            loss_dict["loss_crypto/highlight"] = loss_highlight
            loss_dict["loss_crypto/dec_highlight"] = loss_dec_highlight
            loss_dict["loss_crypto/wrong_highlight"] = loss_wrong_highlight
            loss_dict["loss_crypto/color_outlier"] = loss_color_outlier
            loss_dict["loss_crypto/patch_artifact"] = loss_patch_artifact
            loss_dict["loss_crypto/struct_artifact"] = loss_struct_artifact
            loss_dict["loss_crypto/id_clean_guard"] = loss_id_clean_guard
            loss_dict["loss_crypto/teacher_avoid"] = loss_teacher_avoid
            loss_dict["loss_crypto/tv"] = loss_tv
            loss_dict["loss_crypto/boundary"] = loss_boundary
            loss_dict["loss_crypto/boundary_teacher"] = loss_boundary_teacher
            loss_dict["loss_crypto/nonface_consistency"] = loss_nonface_consistency
            loss_dict["loss_crypto/enc_range"] = loss_enc_range
            loss_dict["loss_crypto/grad"] = loss_grad
            loss_dict["loss_crypto/cap_src"] = loss_cap_src
            loss_dict["loss_crypto/cap_B"] = loss_cap_B
            loss_dict["loss_crypto/dec_ssim"] = loss_dec_ssim
            loss_dict["loss_crypto/dec_lpips"] = loss_dec_lpips
            loss_dict["loss_crypto/dec_floor"] = loss_dec_floor
            loss_dict["loss_crypto/dec_core"] = loss_dec_core
            loss_dict["loss_crypto/dec_boundary"] = loss_dec_boundary
            loss_dict["loss_crypto/dec_range"] = loss_dec_range
            loss_dict["loss_crypto/dec_from_enc"] = loss_dec_from_enc
            loss_dict["loss_crypto/dec_from_enc_id"] = loss_dec_from_enc_id
            loss_dict["loss_crypto/latent_cycle"] = loss_latent_cycle
            loss_dict["loss_crypto/region_identity_budget"] = loss_region_identity_budget
            loss_dict["loss_crypto/identity_direction"] = loss_identity_direction
            loss_dict["loss_crypto/visible_direction"] = loss_visible_direction
            loss_dict["loss_crypto/s3_dec_inv_res"] = loss_s3_dec_inv_res
            loss_dict["loss_crypto/s3_dec_inv_grad"] = loss_s3_dec_inv_grad
            loss_dict["loss_crypto/s3_dec_inv_ring"] = loss_s3_dec_inv_ring
            loss_dict["loss_crypto/geo_enc"] = loss_geo_enc
            loss_dict["loss_crypto/geo_dec"] = loss_geo_dec
            loss_dict["loss_crypto/geo_wrong"] = loss_geo_wrong
            loss_dict["loss_crypto/feature_structure_target"] = loss_feature_structure_target
            loss_dict["loss_crypto/feature_structure_move"] = loss_feature_structure_move
            loss_dict["loss_crypto/feature_structure_outline"] = loss_feature_structure_outline
            loss_dict["loss_crypto/flame_delta_structure"] = loss_flame_delta_structure
            loss_dict["loss_crypto/src_l1_away"] = loss_src_l1_away
            loss_dict["loss_crypto/lpips"] = loss_lpips
            loss_dict["loss_crypto/key_margin"] = loss_key_margin
            loss_dict["loss_crypto/key_orth"] = loss_key_orth
            loss_dict["loss_crypto/key_entropy"] = loss_key_entropy

            loss_dict["loss_pho/rgb.obj"] = rgb_obj_monitor
            loss_dict["loss_pho/rgb.head"] = rgb_obj_monitor
            loss_dict["loss_pho/rgb.basic_head"] = rgb_obj_monitor
            loss_dict["loss_pho/ssim.obj"] = ssim_obj_monitor
            loss_dict["loss_pho/ssim.head"] = ssim_obj_monitor
            loss_dict["metric/arc_sim_A_C"] = sim_A_C
            loss_dict["metric/arc_sim_A_Ahat"] = sim_A_Ahat
            loss_dict["metric/arc_sim_A_Ahat_raw"] = sim_A_Ahat_raw
            loss_dict["metric/arc_sim_A_Ahat_samecrop"] = sim_A_Ahat_samecrop
            loss_dict["metric/arc_sim_A_Ahat_crop_gap"] = sim_A_Ahat_crop_gap
            if bool(self.config.get("crypto.arcface_recovery_nomask", False)):
                loss_dict["metric/arc_sim_A_Ahat_nomask"] = sim_A_Ahat_nomask
            loss_dict["metric/arc_sim_A_wrong"] = sim_A_wrong
            loss_dict["metric/arc_sim_A_B"] = sim_A_B
            loss_dict["metric/arc_sim_A_target"] = sim_A_target
            loss_dict["metric/arc_sim_C_target"] = sim_C_target
            loss_dict["metric/arc_sim_C_avoid"] = sim_C_avoid
            loss_dict["metric/arc_sim_C_teacher"] = sim_C_teacher
            loss_dict["metric/arc_sim_wrong_Ahat"] = sim_wrong_Ahat
            loss_dict["metric/arc_sim_C_mid"] = sim_C_mid
            loss_dict["metric/arc_sim_C_B"] = sim_C_B
            loss_dict["metric/arc_sim_C_wrong"] = sim_C_wrong
            loss_dict["metric/arc_sim_C_Ahat"] = sim_C_Ahat
            loss_dict["metric/key_l2"] = metric_key_l2
            loss_dict["metric/key_cos"] = metric_key_cos
            loss_dict["metric/key_entropy"] = metric_key_entropy
            loss_dict["metric/anon_boost"] = metric_anon_boost
            loss_dict["metric/anon_raw"] = metric_anon_raw
            loss_dict["metric/anon_interval_gate"] = metric_anon_interval_gate
            loss_dict["metric/anon_floor_gate"] = metric_anon_floor_gate
            loss_dict["metric/anon_overshoot_pressure"] = metric_anon_overshoot_pressure
            loss_dict["metric/anon_overshoot_gate"] = metric_anon_overshoot_gate
            loss_dict["metric/key_guard"] = metric_key_guard
            loss_dict["metric/quality_guard"] = metric_quality_guard
            loss_dict["metric/recon_boost"] = metric_recon_boost
            loss_dict["metric/decode_safety"] = metric_decode_safety
            loss_dict["metric/decode_safety_gate"] = metric_decode_safety_gate
            loss_dict["metric/decode_safety_recon"] = metric_decode_safety_recon
            loss_dict["metric/natural_guard"] = metric_natural_guard
            loss_dict["metric/natural_recon_boost"] = metric_natural_recon_boost
            loss_dict["metric/wrong_guard"] = metric_wrong_guard
            loss_dict["metric/wrong_natural_boost"] = metric_wrong_nat_boost
            loss_dict["metric/wrong_emergency_phase"] = metric_wrong_emergency_phase
            loss_dict["metric/s1_wrong_anti_a_boost"] = metric_s1_wrong_anti_a_boost
            loss_dict["metric/ac_rebound"] = metric_ac_rebound
            loss_dict["metric/ac_best"] = metric_ac_best
            loss_dict["metric/ac_rebound_phase"] = metric_ac_rebound_phase
            loss_dict["metric/ac_rebound_bridge"] = metric_ac_rebound_bridge
            loss_dict["metric/b4_nat_alpha"] = torch.tensor(
                b4_c_final_nat_alpha_eff if b4_enable else 0.0,
                device=metric_wrong_guard.device,
            )
            loss_dict["metric/b4_nat_alpha_phase"] = torch.tensor(
                b4_nat_alpha_phase if b4_enable else 0.0,
                device=metric_wrong_guard.device,
            )
            loss_dict["metric/b4_guard_coupling_scale"] = torch.tensor(
                b4_guard_coupling_scale if b4_enable else 0.0,
                device=metric_wrong_guard.device,
            )
            loss_dict["metric/b4_ring_coverage"] = metric_b4_ring_coverage
            loss_dict["metric/target_guard"] = metric_target_guard
            loss_dict["metric/target_avoid_boost"] = metric_target_avoid_boost
            if torch.is_tensor(away_phase_eff):
                loss_dict["metric/away_phase"] = away_phase_eff
            else:
                loss_dict["metric/away_phase"] = torch.tensor(away_phase_eff, device=metric_anon_boost.device)
            if torch.is_tensor(wrong_phase_eff):
                loss_dict["metric/wrong_phase"] = wrong_phase_eff
            else:
                loss_dict["metric/wrong_phase"] = torch.tensor(wrong_phase_eff, device=metric_anon_boost.device)
            loss_dict["metric/wrong_to_c_phase"] = wrong_to_c_phase_eff
            loss_dict["metric/target_phase"] = torch.tensor(target_phase, device=metric_anon_boost.device)
            loss_dict["metric/direct_id_phase"] = metric_direct_id_phase
            loss_dict["metric/nonface_phase"] = torch.tensor(nonface_phase_eff, device=metric_anon_boost.device)
            loss_dict["metric/s3_phase"] = torch.tensor(s3_phase, device=metric_anon_boost.device)
            loss_dict["metric/s4_phase"] = torch.tensor(s4_phase, device=metric_anon_boost.device)
            loss_dict["metric/b6_stage2_gate"] = torch.tensor(
                b6_stage2_gate if b6_two_stage_enable else 1.0,
                device=metric_anon_boost.device,
            )
            loss_dict["metric/s2_stage2_gate"] = torch.tensor(
                s2_stage2_gate if s2_two_stage_enable else 1.0,
                device=metric_anon_boost.device,
            )
            loss_dict["metric/geo_shift_enc"] = metric_geo_shift_enc
            loss_dict["metric/geo_shift_wrong"] = metric_geo_shift_wrong
            loss_dict["metric/flame_warp_shift"] = metric_flame_warp_shift
            loss_dict["metric/feature_structure_gate"] = metric_feature_structure_gate
            loss_dict["metric/feature_structure_ca"] = metric_feature_structure_ca
            loss_dict["metric/feature_structure_cb"] = metric_feature_structure_cb
            loss_dict["metric/feature_structure_outline"] = metric_feature_structure_outline
            loss_dict["metric/flame_delta_gate"] = metric_flame_delta_gate
            loss_dict["metric/flame_delta_ca"] = metric_flame_delta_ca
            loss_dict["metric/flame_delta_cb"] = metric_flame_delta_cb
            loss_dict["metric/flame_delta_ratio"] = metric_flame_delta_ratio
            loss_dict["metric/flame_delta_cos"] = metric_flame_delta_cos
            loss_dict["metric/src_l1_C_A"] = metric_src_l1
            loss_dict["metric/nonface_l1"] = metric_nonface_l1
            loss_dict["metric/wrong_sep_l1"] = metric_wrong_sep_l1
            loss_dict["metric/wrong_feature_l1"] = metric_wrong_feature_l1
            loss_dict["metric/skin_luma_gap"] = metric_skin_luma_gap
            loss_dict["metric/skin_chroma_gap"] = metric_skin_chroma_gap
            loss_dict["metric/skin_coverage"] = metric_skin_coverage
            loss_dict["metric/chroma_gap"] = metric_chroma_gap
            loss_dict["metric/chroma_luma_gap"] = metric_chroma_luma_gap
            loss_dict["metric/dec_chroma_gap"] = metric_dec_chroma_gap
            loss_dict["metric/wrong_chroma_gap"] = metric_wrong_chroma_gap
            loss_dict["metric/wrong_to_c_l1"] = metric_wrong_to_c_l1
            loss_dict["metric/color_outlier_gap"] = metric_color_outlier_gap
            loss_dict["metric/patch_luma_gap"] = metric_patch_luma_gap
            loss_dict["metric/patch_grad_gap"] = metric_patch_grad_gap
            loss_dict["metric/struct_luma_gap"] = metric_struct_luma_gap
            loss_dict["metric/struct_grad_gap"] = metric_struct_grad_gap
            loss_dict["metric/struct_edge_gap"] = metric_struct_edge_gap
            loss_dict["metric/id_clean_luma_gap"] = metric_id_clean_luma_gap
            loss_dict["metric/id_clean_struct_gap"] = metric_id_clean_struct_gap
            loss_dict["metric/id_clean_color_gap"] = metric_id_clean_color_gap
            loss_dict["metric/id_artifact_pressure"] = metric_id_artifact_pressure
            loss_dict["metric/highlight_peak"] = metric_highlight_peak
            loss_dict["metric/highlight_coverage"] = metric_highlight_coverage
            loss_dict["metric/dec_highlight_peak"] = metric_dec_highlight_peak
            loss_dict["metric/dec_highlight_coverage"] = metric_dec_highlight_coverage
            loss_dict["metric/wrong_highlight_peak"] = metric_wrong_highlight_peak
            loss_dict["metric/wrong_highlight_coverage"] = metric_wrong_highlight_coverage
            loss_dict["metric/red_rg_gap"] = metric_red_rg
            loss_dict["metric/red_rb_gap"] = metric_red_rb
            loss_dict["metric/eye_luma_gap"] = metric_eye_luma_gap
            loss_dict["metric/eye_spec_peak"] = metric_eye_spec_peak
            loss_dict["metric/eye_dark_gap"] = metric_eye_dark_gap
            loss_dict["metric/eye_blue_gap"] = metric_eye_blue_gap
            loss_dict["metric/eye_shortcut_pressure"] = metric_eye_shortcut_pressure
            loss_dict["metric/eye_shortcut_gate"] = metric_eye_shortcut_gate
            loss_dict["metric/eye_cov"] = metric_eye_cov
            loss_dict["metric/oral_luma_gap"] = metric_oral_luma_gap
            loss_dict["metric/oral_spec_peak"] = metric_oral_spec_peak
            loss_dict["metric/oral_artifact_pressure"] = metric_oral_artifact_pressure
            loss_dict["metric/oral_cov"] = metric_oral_cov
            loss_dict["metric/feature_cov"] = metric_feature_cov
            loss_dict["metric/region_carrier_gate"] = metric_region_carrier_gate
            loss_dict["metric/region_change"] = metric_region_change
            loss_dict["metric/region_lowfreq_change"] = metric_region_lowfreq_change
            loss_dict["metric/region_teacher_gap"] = metric_region_teacher_gap
            loss_dict["metric/region_cov"] = metric_region_cov
            loss_dict["metric/identity_carrier_l1"] = metric_identity_carrier_l1
            loss_dict["metric/identity_carrier_rms"] = metric_identity_carrier_rms
            loss_dict["metric/identity_carrier_max"] = metric_identity_carrier_max
            loss_dict["metric/region_identity_l1"] = metric_region_identity_l1
            loss_dict["metric/region_identity_rms"] = metric_region_identity_rms
            loss_dict["metric/region_identity_max"] = metric_region_identity_max
            loss_dict["metric/region_identity_tv"] = metric_region_identity_tv
            loss_dict["metric/region_identity_spike"] = metric_region_identity_spike
            loss_dict["metric/latent_cycle_l1"] = metric_latent_cycle_l1
            loss_dict["metric/latent_cycle_rms"] = metric_latent_cycle_rms
            loss_dict["metric/latent_cycle_max"] = metric_latent_cycle_max
            loss_dict["metric/latent_encrypt_delta_l1"] = metric_latent_encrypt_delta_l1
            loss_dict["metric/identity_direction_cos"] = metric_identity_direction_cos
            loss_dict["metric/visible_direction_cos"] = metric_visible_direction_cos
            loss_dict["metric/visible_direction_mag"] = metric_visible_direction_mag
            loss_dict["metric/identity_shortcut_gate"] = metric_identity_shortcut_gate
            loss_dict["metric/identity_stall_gate"] = metric_identity_stall_gate
            loss_dict["metric/pair_route_gate"] = metric_pair_route_gate
            loss_dict["metric/pair_route_structure_need"] = metric_pair_route_structure_need
            loss_dict["metric/pair_route_regress_gate"] = metric_pair_route_regress_gate
            loss_dict["metric/pair_route_clean_gate"] = metric_pair_route_clean_gate
            loss_dict["metric/pair_route_carrier_gate"] = metric_pair_route_carrier_gate
            loss_dict["metric/region_decode_gate"] = metric_region_decode_gate
            loss_dict["metric/pair_difficulty"] = metric_pair_difficulty
            loss_dict["metric/pair_teacher_boost"] = metric_pair_teacher_boost
            loss_dict["metric/pair_natural_boost"] = metric_pair_natural_boost
            loss_dict["metric/artifact_pressure"] = metric_artifact_pressure
            loss_dict["metric/artifact_natural_boost"] = metric_artifact_natural_boost
            loss_dict["metric/artifact_teacher_damp"] = metric_artifact_teacher_damp
            loss_dict["metric/artifact_anon_damp"] = metric_artifact_anon_damp
            loss_dict["metric/artifact_wrong_damp"] = metric_artifact_wrong_damp
            loss_dict["metric/wrong_to_c_safe_gate"] = metric_wrong_to_c_safe_gate
            loss_dict["metric/teacher_natural_alpha"] = torch.tensor(
                float(self.config.get("crypto.teacher_natural_alpha", 0.65)),
                device=metric_anon_boost.device,
            )
            loss_dict["metric/pair_anon_damp"] = metric_pair_anon_damp

            if "teacher_hit_rate" in self.buffer:
                loss_dict["metric/teacher_hit_rate"] = self.buffer["teacher_hit_rate"]
            if "teacher_fallback_rate" in self.buffer:
                loss_dict["metric/teacher_fallback_rate"] = self.buffer["teacher_fallback_rate"]
            if "teacher_missing_rate" in self.buffer:
                loss_dict["metric/teacher_missing_rate"] = self.buffer["teacher_missing_rate"]

            loss_dict["loss"] = loss
            return loss_dict
