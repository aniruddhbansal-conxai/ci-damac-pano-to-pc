"""SuperPoint + LightGlue on perspective views cut from equirect panoramas.

Each pano -> 12 views (8 at the horizon, 4 looking 45deg down). Keypoints are
returned in equirect pixel coordinates (convention-free), with a per-pano id
(index into the concatenation over views). Extraction is deterministic, so
descriptors need not be stored: re-extract to match new images later.
"""
from __future__ import annotations

import dataclasses

import cv2
import numpy as np
import torch
from lightglue import LightGlue, SuperPoint

from .sphere import pixel_lonlat, render_view, view_rays

VIEWS = [(y, 0.0) for y in range(0, 360, 45)] + [(y, -45.0) for y in range(0, 360, 90)]
FOV, SIZE = 90.0, 1024
NADIR_MASK_DEG = -65.0   # tripod / blurred area below this latitude
MAX_KP = 2048
MAX_YAW_GAP = 90.0       # only match views whose yaw differs by at most this
CONTRAST_WIN = 19         # px window (~1.7 deg at 1024 px / 90 deg) for the contrast mask


@dataclasses.dataclass
class PanoFeatures:
    views: list[dict]          # LightGlue feature dicts (on device), one per view
    offsets: np.ndarray        # first keypoint id of each view
    xy: np.ndarray             # (N, 2) equirect pixel coords of all keypoints
    view_of: np.ndarray        # (N,) view index of each keypoint
    size: tuple[int, int]      # equirect (W, H)
    scores: np.ndarray | None = None   # (N,) SuperPoint detection score of each keypoint


def yaw_gap(a: float, b: float) -> float:
    d = abs(a - b) % 360
    return min(d, 360 - d)


def _view_to_equirect(kp, ex, ey):
    if not len(kp):
        return np.zeros((0, 2), np.float32)
    mx, my = kp[:, :1], kp[:, 1:]
    x = cv2.remap(ex, mx, my, cv2.INTER_LINEAR)[:, 0]
    y = cv2.remap(ey, mx, my, cv2.INTER_LINEAR)[:, 0]
    xi = ex[np.clip(my.astype(int)[:, 0], 0, SIZE - 1), np.clip(mx.astype(int)[:, 0], 0, SIZE - 1)]
    x = np.where(np.abs(x - xi) > 2, np.nan, x)  # bilinear across the 0/360 seam
    return np.stack([x, y], 1)


class Matcher:
    """blur_sigma > 0: Gaussian blur of the equirect (px) before the views are cut (JPEG 8x8 block edges).
    min_contrast > 0: keypoints where the view's local contrast (grey-level std, CONTRAST_WIN px window,
    ~1.7 deg) is below it are dropped BEFORE the MAX_KP selection, so the quota goes to textured regions.
    Defaults keep the original behaviour."""

    def __init__(self, device: str | torch.device = "cuda", blur_sigma: float = 0.0, min_contrast: float = 0.0):
        self.dev = torch.device(device)
        self.blur_sigma, self.min_contrast = blur_sigma, min_contrast
        self.extractor = SuperPoint(max_num_keypoints=None if min_contrast > 0 else MAX_KP).eval().to(self.dev)
        self.matcher = LightGlue(features="superpoint").eval().to(self.dev)
        self.rays = [view_rays(y, p, FOV, SIZE) for y, p in VIEWS]

    @torch.inference_mode()
    def extract(self, image_path) -> PanoFeatures:
        eq = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2GRAY)
        if self.blur_sigma > 0:
            eq = cv2.GaussianBlur(eq, (0, 0), self.blur_sigma)
        h, w = eq.shape
        views, xys, vof, offsets, scs, n = [], [], [], [], [], 0
        for vi, r in enumerate(self.rays):
            img, ex, ey = render_view(eq, r)
            t = torch.from_numpy(img).float()[None, None].to(self.dev) / 255.0
            f = self.extractor.extract(t)
            if self.min_contrast > 0:                                   # mask, then keep the MAX_KP best
                g = img.astype(np.float32)
                tex = np.sqrt(np.maximum(cv2.blur(g * g, (CONTRAST_WIN, CONTRAST_WIN)) - cv2.blur(g, (CONTRAST_WIN, CONTRAST_WIN)) ** 2, 0))
                k0 = f["keypoints"][0].cpu().numpy()
                ok = tex[np.clip(k0[:, 1].astype(int), 0, SIZE - 1), np.clip(k0[:, 0].astype(int), 0, SIZE - 1)] >= self.min_contrast
                idx = np.where(ok)[0]
                sc0 = f["keypoint_scores"][0].cpu().numpy()
                idx = idx[np.argsort(-sc0[idx])[:MAX_KP]]
                sel = torch.from_numpy(np.sort(idx)).to(self.dev)
                f = {k: (v if k == "image_size" else v[:, sel]) for k, v in f.items()}
            kp = f["keypoints"][0].cpu().numpy().astype(np.float32)
            sc = f["keypoint_scores"][0].cpu().numpy().astype(np.float32)
            exy = _view_to_equirect(kp, ex, ey)
            _, lat = pixel_lonlat(exy[:, 0], exy[:, 1], w, h)
            keep = (np.degrees(lat) > NADIR_MASK_DEG) & np.isfinite(exy[:, 0])
            km = torch.from_numpy(keep).to(self.dev)
            f = {k: (v if k == "image_size" else v[:, km]) for k, v in f.items()}
            views.append(f)
            offsets.append(n)
            xys.append(exy[keep])
            scs.append(sc[keep])
            vof.append(np.full(keep.sum(), vi))
            n += int(keep.sum())
        return PanoFeatures(views, np.array(offsets), np.vstack(xys).astype(np.float32),
                            np.concatenate(vof), (w, h), np.concatenate(scs))

    @torch.inference_mode()
    def match(self, fa: PanoFeatures, fb: PanoFeatures, with_scores: bool = False):
        """(M, 2) keypoint id pairs (id in fa, id in fb), duplicates removed.
        with_scores: also return (M,) LightGlue match confidence (highest over the view pairs)."""
        out, conf = [], []
        for i, va in enumerate(fa.views):
            for j, vb in enumerate(fb.views):
                if yaw_gap(VIEWS[i][0], VIEWS[j][0]) > MAX_YAW_GAP:
                    continue
                if va["keypoints"].shape[1] < 8 or vb["keypoints"].shape[1] < 8:
                    continue
                r = self.matcher({"image0": va, "image1": vb})
                m = r["matches"][0].cpu().numpy()
                if len(m):
                    out.append(np.stack([m[:, 0] + fa.offsets[i], m[:, 1] + fb.offsets[j]], 1))
                    conf.append(r["scores"][0].cpu().numpy().astype(np.float32))
        if not out:
            return (np.zeros((0, 2), np.int64), np.zeros(0, np.float32)) if with_scores else np.zeros((0, 2), np.int64)
        allm, allc = np.vstack(out), np.concatenate(conf)
        u, inv = np.unique(allm, axis=0, return_inverse=True)
        if not with_scores:
            return u
        c = np.zeros(len(u), np.float32); np.maximum.at(c, inv.ravel(), allc)
        return u, c
