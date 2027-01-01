"""Pano retrieval across scans with DINOv2 (no metadata).

Each pano -> 8 horizon views (90 deg FOV, 448 px), one descriptor per view
(normalised CLS token + mean patch token). Two scans' images differ by one
unknown heading, shared by all panos of a scan, so similarity is computed for
all 8 cyclic view shifts k (B view yaw = A view yaw + 45 k) and one global
shift is chosen for the whole scan.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from .sphere import render_view, view_rays

HUB_DIR = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
YAWS = list(range(0, 360, 45))
SIZE = 448
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Retriever:
    def __init__(self, device="cuda", model="dinov2_vitl14"):
        self.dev = torch.device(device)
        self.model = torch.hub.load(str(HUB_DIR), model, source="local").eval().to(self.dev)
        self.rays = [view_rays(y, 0.0, 90.0, SIZE) for y in YAWS]

    @torch.inference_mode()
    def describe(self, image_path) -> np.ndarray:
        eq = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        views = np.stack([(render_view(eq, r)[0] - MEAN) / STD for r in self.rays])
        x = torch.from_numpy(views).permute(0, 3, 1, 2).to(self.dev)
        f = self.model.forward_features(x)
        d = torch.cat([torch.nn.functional.normalize(f["x_norm_clstoken"], dim=1),
                       torch.nn.functional.normalize(f["x_norm_patchtokens"].mean(1), dim=1)], 1)
        return torch.nn.functional.normalize(d, dim=1).cpu().numpy()      # (8, 2*D)


def shifted_similarity(DA: np.ndarray, DB: np.ndarray) -> np.ndarray:
    """S[a, b, k] = mean over views v of DA[a, v] . DB[b, (v + k) % 8]."""
    nv = DA.shape[1]
    return np.stack([np.einsum("avd,bvd->ab", DA, np.roll(DB, -k, axis=1)) / nv for k in range(nv)], -1)


def global_shift(S: np.ndarray) -> int:
    """Shift k that best explains the strongest A match of every B pano."""
    return int(np.argmax(S.max(0).sum(0)))
