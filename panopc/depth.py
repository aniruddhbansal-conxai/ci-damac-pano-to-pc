"""Monocular panoramic depth (MoGe-1, panorama mode).

MoGe predicts points on 12 perspective views (icosahedron
vertices, 90deg FOV, 512 px) and merges their LOG-DEPTH GRADIENTS into one
equirect distance map by least squares. The merged map is therefore only
defined up to a global scale: scale is fitted afterwards against the sparse
3D points (Matterport poses), see `scripts/p2_depth.py`.

The output is a distance along each pixel's ray, on the same pixel grid as
the input (downsampled), so it is independent of the pixel->ray convention.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import torch

#: Depth model: MoGe-1 (Ruicheng/moge-vitl, MIT). Runs A-E used MoGe-2 (microsoft/moge-2-vitl-normal);
#: another model can be set with PANOPC_DEPTH_MODEL.
MODEL_ID = os.environ.get("PANOPC_DEPTH_MODEL", "Ruicheng/moge-vitl")


class PanoDepth:
    def __init__(self, device: str = "cuda", model_id: str = MODEL_ID):
        if "moge-2" in model_id:
            from moge.model.v2 import MoGeModel
        else:
            from moge.model.v1 import MoGeModel
        self.dev = torch.device(device)
        self.model = MoGeModel.from_pretrained(model_id).to(self.dev).eval()
        self.model_id = model_id

    @torch.inference_mode()
    def __call__(self, image_path, merge_size=(1920, 960), view_res=512, batch=10):
        import utils3d
        from moge.utils.panorama import get_panorama_cameras, merge_panorama_depth, split_panorama_image

        rgb = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        extr, intr = get_panorama_cameras()
        views = split_panorama_image(rgb, extr, intr, view_res)
        dists, masks = [], []
        for i in range(0, len(views), batch):
            t = torch.tensor(np.stack(views[i:i + batch]) / 255, dtype=torch.float32, device=self.dev).permute(0, 3, 1, 2)
            fov_x, _ = np.rad2deg(utils3d.np.intrinsics_to_fov(np.array(intr[i:i + batch])))
            out = self.model.infer(t, fov_x=torch.tensor(fov_x, dtype=torch.float32, device=self.dev), apply_mask=False)
            dists.extend(list(out["points"].norm(dim=-1).cpu().numpy()))
            masks.extend(list(out["mask"].cpu().numpy()))
        w, h = merge_size
        dist, mask = merge_panorama_depth(w, h, dists, masks, extr, intr)
        return dist.astype(np.float32), mask
