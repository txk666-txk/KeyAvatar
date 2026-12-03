import os

import cv2
import numpy as np
import torch
import torch.nn as nn

class NullHairWrapper(nn.Module):
    """No-op hair wrapper for face-only crypto runs.

    When pipe.use_hair=false, the hair branch is not rendered or supervised.
    Avoiding the removed Gaussian hair renderer saves its model and optimizer
    state without changing face crypto training.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.img_h, self.img_w = cfg["data.img_h"], cfg["data.img_w"]
        self.buffer = {}

    def set_train(self):
        pass

    def set_eval(self):
        pass

    def get_model(self, key):
        raise KeyError(f"NullHairWrapper has no model: {key}")

    def update_use_flags(self, step):
        pass

    def update_xyz_lr(self, step, optimizer):
        pass

    def get_optim_params(self):
        return []

    def restore_models(self, state_dict, optimizer, global_step, logger=None):
        if logger:
            logger.info("[NullHairWrapper] pipe.use_hair=false, skip hair checkpoint restore.")

    def render(self, *args, **kwargs):
        return None

    def render_with_trans(self, *args, **kwargs):
        return None

    def compute_losses(self, outputs, gt_hair, hair_mask, erode_hair_mask, step):
        self.buffer["gt_hair"] = gt_hair
        zero = torch.tensor(0.0, device=gt_hair.device)
        return zero, {
            "loss_pho/rgb.hair": zero,
            "loss_geo/silh.hair": zero,
            "loss_pho/ssim.hair": zero,
            "loss_reg/silh.solid_hair": zero,
        }

    def visualize(self, savedir, outputs, step):
        white_img = np.ones((self.img_h, self.img_w, 3), dtype=np.float32)

        raster_hairmask = white_img
        if outputs.get("raster_hairmask", None) is not None:
            raster_hairmask = outputs["raster_hairmask"][0, ..., None].detach().cpu().numpy().repeat(3, axis=-1)
        cv2.imwrite(os.path.join(savedir, "hairmask_it{}.png".format(step)), raster_hairmask * 255)

        if "gt_hair" in self.buffer:
            gt_hair = self.buffer["gt_hair"][0].detach().cpu().numpy()
        elif outputs.get("gt_hair", None) is not None:
            gt_hair = outputs["gt_hair"][0].detach().cpu().numpy()
        else:
            gt_hair = white_img
        cv2.imwrite(os.path.join(savedir, "hairgt_it{}.png".format(step)), gt_hair * 255)

        render_hair = white_img
        if outputs.get("render_hair", None) is not None:
            render_hair = outputs["render_hair"][0].detach().cpu().numpy()
        cv2.imwrite(os.path.join(savedir, "hair_it{}.png".format(step)), render_hair * 255)

        return {"raster_hairmask": raster_hairmask, "gt_hair": gt_hair, "render_hair": render_hair}

    def state_dict(self):
        return {}
