"""Planar surfaces in one pano's metric depth (version C).

Components: region growing on a coarse grid (a neighbour joins if its normal is within GROW_DEG of the
region's running mean normal and there is no depth jump), then regions on the same plane are merged
(normals within MERGE_DEG, offsets within MERGE_M), also when they do not touch.

Plane of a flat vertical component, first source that passes:
  edge     wall-floor line: wall base points from the floor plane (distance = camera height / -ray_z), a
           2D line through them gives the direction; position from the agreeing anchors (edge) or, without
           them, the median of the depth along that direction (edge_depth)
  anchors_line   2D line through the anchors inside (vertical plane: 2 unknowns), only when they span the wall
  anchors  direction from the depth, position = largest group of agreeing anchor offsets, accepted when the
           position is known to < POS_SE_M (spread / sqrt(n))
  floor_edge     direction from the depth, position from the wall base points (median)
"""
from __future__ import annotations

from collections import deque

import numpy as np

G, GROW_DEG, MERGE_DEG, MERGE_M = 4, 8.0, 5.0, 0.06
MIN_PIX = 0.003            # component share of the pano
FLAT_REL = 0.015           # flat: median residual / median distance
VERT_DEG = 5.0             # snap to vertical within this
EDGE_MAX_SHIFT_PX = 6.0   # largest floor-mask shortfall searched (px)
EDGE_GAP_PX = 20           # floor may start this far below the wall's lowest pixel (skirting, segmentation gap)
LINE_THR_M = 0.02
MAX_DIR_DIFF_DEG = 15.0    # a line direction must roughly agree with the depth direction
ANCHOR_SPAN_M = 1.5
POS_SE_M = 0.01
rng = np.random.default_rng(0)


def grow_regions(mask, n, D):
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32); cg = np.cos(np.radians(GROW_DEG)); k = 0
    for sy, sx in np.argwhere(mask):
        if lab[sy, sx]:
            continue
        k += 1; lab[sy, sx] = k; acc = n[sy, sx].copy(); q = deque([(sy, sx)])
        while q:
            y, x = q.popleft(); mean = acc / np.linalg.norm(acc)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, (x + dx) % w
                if 0 <= yy < h and mask[yy, xx] and not lab[yy, xx] and n[yy, xx] @ mean > cg \
                        and max(D[yy, xx], D[y, x]) / max(min(D[yy, xx], D[y, x]), 1e-6) < 1.05:
                    lab[yy, xx] = k; acc += n[yy, xx]; q.append((yy, xx))
    return lab


def merge_regions(lab, X, min_px):
    ids = [i for i in np.unique(lab[lab > 0]) if (lab == i).sum() >= min_px // 4]
    planes = {}
    for i in ids:
        P = X[lab == i]; c = P.mean(0); _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        nn = vt[2] if vt[2] @ c > 0 else -vt[2]; planes[i] = (nn, float(nn @ c))
    parent = {i: i for i in ids}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    cm = np.cos(np.radians(MERGE_DEG))
    for a in ids:
        for b in ids:
            if a < b and planes[a][0] @ planes[b][0] > cm and abs(planes[a][1] - planes[b][1]) < MERGE_M:
                parent[find(a)] = find(b)
    out = np.zeros_like(lab)
    for i in ids:
        out[lab == i] = find(i)
    return out


def line_xy(P, thr, iters=300):
    """RANSAC 2D line through points P (N,2): unit normal m, offset o (m . p = o), inlier mask, span."""
    if len(P) < 2:
        return None
    best = None
    for _ in range(iters):
        a, b = P[rng.choice(len(P), 2, replace=False)]
        d = b - a; nd = np.linalg.norm(d)
        if nd < 1e-6:
            continue
        m = np.array([-d[1], d[0]]) / nd
        inl = np.abs(P @ m - m @ a) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 2:
        return None
    Q = P[best]; c = Q.mean(0); _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
    m = vt[1]; t = (Q - c) @ vt[0]
    return m, float(m @ c), best, float(np.ptp(t))


def robust_offset(offs, dist, wts=None):
    tol = max(0.02, 0.015 * dist)
    wts = np.ones(len(offs)) if wts is None else wts
    cnt = ((np.abs(offs[:, None] - offs[None, :]) < tol) * wts[None, :]).sum(1)
    inl = np.abs(offs - offs[int(np.argmax(cnt))]) < tol
    if inl.sum() < 5 or inl.mean() < 0.4:
        return None
    o = float(np.median(offs[inl])); se = 1.25 * float(np.median(np.abs(offs[inl] - o))) / np.sqrt(inl.sum())
    return (o, int(inl.sum())) if se < POS_SE_M else None


def _horiz(m2, ref):
    n = np.array([m2[0], m2[1], 0.0]); n /= np.linalg.norm(n)
    return n if n @ ref > 0 else -n


def component_plane(comp, D, n, rays, A, fmask, hc, use_edge=True, ray_fn=None):
    """Plane (normal, offset, source) for one flat component, camera-relative; None if no source passes.
    A: anchors inside the component (camera-relative, (N,3)). ray_fn(u, v): rays at sub-pixel coordinates."""
    X = D[comp][:, None] * rays[comp]; c0 = X.mean(0); dmed = float(np.median(D[comp]))
    nm = n[comp].mean(0); nm /= np.linalg.norm(nm); nm = nm if nm @ c0 > 0 else -nm
    if abs(nm[2]) >= np.sin(np.radians(VERT_DEG)):
        return None                                                   # C: vertical surfaces only
    nm = np.array([nm[0], nm[1], 0.0]); nm /= np.linalg.norm(nm)
    cosmax = np.cos(np.radians(MAX_DIR_DIFF_DEG))
    # wall base points from the floor plane. The floor mask stops a few px short of the true wall-floor edge;
    # 1 px there is ~ d^2 / h of distance, so the shortfall pulls far base points in more than near ones and
    # bends the line. Shift all edge rows by k px (sub-pixel) and keep the k that makes them most collinear.
    cols, rows = [], []
    if use_edge and fmask is not None and fmask.any():
        for u in np.unique(np.where(comp)[1])[::2]:
            cr = np.where(comp[:, u])[0]; fr = np.where(fmask[:, u])[0]
            if len(cr) and len(fr):
                fr = fr[fr > cr.max()]
                if len(fr) and fr.min() - cr.max() <= EDGE_GAP_PX:
                    cols.append(u); rows.append(fr.min())
    base = np.zeros((0, 3))
    if len(cols) >= 15 and ray_fn is not None:
        cols, rows = np.array(cols, float), np.array(rows, float)
        best = None
        for k in np.arange(0.0, EDGE_MAX_SHIFT_PX + 0.01, 0.5):
            r = ray_fn(cols, rows - k); ok = r[:, 2] < -0.05
            if ok.sum() < 15:
                continue
            B_ = hc / -r[ok, 2:3] * r[ok]
            f = line_xy(B_[:, :2], LINE_THR_M)
            if f is None:
                continue
            res = float(np.sqrt(np.mean((B_[f[2], :2] @ f[0] - f[1]) ** 2)))
            score = res / max(f[2].mean(), 1e-3)
            if best is None or score < best[0]:
                best = (score, B_, f, k)
        if best is not None:
            _, base, f, kbest = best
            if f[2].mean() >= 0.7 and f[3] >= 0.8:
                nn = _horiz(f[0], nm)
                if nn @ nm > cosmax:
                    # the line fixes the direction; the position comes from the agreeing anchors, else the depth
                    r = robust_offset(A @ nn, dmed) if len(A) >= 5 else None
                    if r is not None:
                        return nn, r[0], "edge"
                    return nn, float(np.median(X @ nn)), "edge_depth"
    if len(A) >= 8:
        f = line_xy(A[:, :2], max(LINE_THR_M, 0.015 * dmed))
        if f is not None and f[2].sum() >= 8 and f[2].mean() >= 0.5 and f[3] >= ANCHOR_SPAN_M:
            nn = _horiz(f[0], nm)
            if nn @ nm > cosmax:
                return nn, float(np.median(A[f[2]] @ nn)), "anchors_line"
    if len(A) >= 5:
        r = robust_offset(A @ nm, dmed)
        if r is not None:
            return nm, r[0], "anchors"
    if len(base) >= 10:
        return nm, float(np.median(base @ nm)), "floor_edge"
    return None
