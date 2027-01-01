"""Main-floor pixels of a panorama: segmentation (OneFormer classes, tools/segment_pano.py) + surface
normals from the depth shape + height consistency + connectivity. Pipeline module: uses only the
panorama, its depth, its pose and Matterport's floor point (re-estimated when inconsistent).

Floor (any level): segment floor/outdoor ground AND normal up (or confident segment), never stairs.
Main floor       : floor connected to the floor under the camera AND height-consistent (tolerance grows
                   with distance). Camera height re-estimated from nearby floor pixels when Matterport's
                   floor point disagrees by > REEST m.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, label

NADIR_DEG = -65.0
ANG, CONF, MIN_PIX, REEST = 25.0, 0.75, 0.002, 0.12
VETO, ON_STAIRS = 30.0, 0.3        # v4: normal veto angle; share of stairs under the camera = standing on stairs
FLOOR, STAIRS, GROUND = 2, 4, 8          # class ids of tools/segment_pano.py


def normals(D, rays, step=3):
    X = D[..., None] * rays
    du = np.roll(X, -step, axis=1) - np.roll(X, step, axis=1)
    dv = np.zeros_like(X); dv[step:-step] = X[2 * step:] - X[:-2 * step]
    n = np.cross(du, dv); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    return n * -np.sign((n * rays).sum(-1, keepdims=True))


def components(mask, keep_fn):
    """Connected components with horizontal wrap-around; keep those for which keep_fn(mask) is True."""
    h, w = mask.shape
    big = np.hstack([mask, mask[:, :w // 4]])
    lab, n = label(big, structure=np.ones((3, 3)))
    a, b = lab[:, :w // 4], lab[:, w:w + w // 4]
    remap = np.arange(n + 1)
    for x, y in set(zip(b[(a > 0) & (b > 0)].tolist(), a[(a > 0) & (b > 0)].tolist())):
        remap[remap == x] = remap[y]
    lab = remap[lab][:, :w]
    out = np.zeros_like(mask)
    for k in np.unique(lab[lab > 0]):
        m = lab == k
        if keep_fn(m):
            out |= m
    return out


def main_floor(D, valid, rays, seg, conf, cam_height, version="v4", reest_m=REEST):
    """D: metric(ish) distance map, rays: world unit rays, seg/conf: class map and confidence.
    Returns (main-floor mask, camera height used, re-estimated?)."""
    h, w = D.shape
    n = normals(D, rays); rz = rays[..., 2]
    lat = (0.5 - (np.arange(h)[:, None] + 0.5) / h) * 180 * np.ones((1, w))
    floorlike = (seg == FLOOR) | (seg == GROUND)
    region = (lat < -2) & (lat > NADIR_DEG) & (seg != STAIRS)
    if version == "v3":
        cz = np.cos(np.radians(ANG)); sure = conf > CONF
        anyf = floorlike & region & ((n[..., 2] > cz) | (sure & (lat < -10)))
    else:
        # v4: the segmentation carries the decision; the normal only vetoes clearly tilted surfaces
        # (rough floors: bathroom tiles, pavers, debris), and holes enclosed by floor are filled
        # unless tilted or on a depth edge
        upright = n[..., 2] > np.cos(np.radians(VETO))
        k = np.ones((3, 3), np.uint8)
        edge = cv2.dilate(D, k) / np.maximum(cv2.erode(D, k), 1e-6) > 1.04
        anyf = floorlike & region & (conf > 0.5) & upright
        filled = binary_fill_holes(anyf)
        anyf |= filled & region & upright & ~edge
        # camera standing on stairs: no floor at its own level
        band = (lat > NADIR_DEG) & (lat < NADIR_DEG + 15)
        labelled = band & ((seg == STAIRS) | floorlike)
        if labelled.sum() and ((seg == STAIRS) & band).sum() / labelled.sum() > ON_STAIRS:
            return np.zeros_like(anyf), cam_height, False
    anyf = components(anyf, lambda m: m.mean() > MIN_PIX)
    near = anyf & valid & (D < 2.5) & (rz < -0.3)
    hdata = float(np.median(D[near] * -rz[near])) if near.sum() > 500 else cam_height
    reest = abs(hdata - cam_height) > reest_m
    hc = hdata if reest else cam_height
    dplane = np.where(rz < -0.02, hc / np.maximum(-rz, 1e-6), np.inf)
    tol = np.clip(0.06 + 0.03 * np.maximum(dplane - 2, 0), 0.06, 0.20)
    seed = (lat > NADIR_DEG) & (lat < NADIR_DEG + 8)
    main = components(anyf & valid & (np.abs(D / dplane - 1) < tol), lambda m: (m & seed).any() and m.mean() > MIN_PIX)
    return main, hc, bool(reest)
