"""Draw a triangle mesh into an equirect pano on the GPU (z-buffer): depth and the id of the first triangle hit per pixel.

Used by scripts/p3_surface.py (surface depth per pano) and scripts/p3_regions.py (exact visibility: a triangle is seen
by a camera where it is the first hit, no depth tolerance).
"""
import numpy as np
import torch

MAX_BBOX, CHUNK = 4096, 20_000_000          # triangles covering more pixels than MAX_BBOX are skipped (too close / huge)
BIG_BBOX = 4_000_000


class Proj:
    """World direction -> equirect pixel coordinates (as panopc.sphere.ray_to_pixel, on the GPU)."""
    def __init__(self, conv, tilt, w, h, dev):
        self.s, self.l0, self.b0 = conv.lon_sign, np.radians(conv.lon0_deg), np.radians(conv.lat0_deg)
        self.T = torch.tensor(np.eye(3) if tilt is None else tilt, dtype=torch.float32, device=dev); self.w, self.h = w, h

    def __call__(self, v):                                              # v: (n,3) not normalised
        d = v @ self.T; d = d / torch.linalg.norm(d, dim=1, keepdim=True).clamp_min(1e-9)
        lon = self.s * torch.atan2(d[:, 1], d[:, 0]) + self.l0; lat = torch.asin(d[:, 2].clamp(-1, 1)) + self.b0
        return torch.remainder(lon / (2 * np.pi), 1.0) * self.w - 0.5, (0.5 - lat / np.pi) * self.h - 0.5


def draw(V, F, center, conv, tilt, w, h, max_d, min_d=0.2, ids=False, max_bbox=MAX_BBOX):
    """V (nv,3) float32, F (nf,3) long: torch tensors on one device. Returns depth (h,w) float32 numpy (0 = no mesh),
    the number of triangles skipped as too large (bounding box over max_bbox pixels; the default keeps
    p3_surface.py's behaviour, the optimal view passes BIG_BBOX so large flat triangles near a camera are drawn), and
    with ids=True also the first-hit triangle id per pixel (-1 = none)."""
    dev = V.device
    c = torch.tensor(center, dtype=torch.float32, device=dev); pr = Proj(conv, tilt, w, h, dev)
    v = V - c; dist = torch.linalg.norm(v, dim=1); near = dist < max_d + 0.5
    x, y = pr(v); fsel = torch.nonzero(near[F].all(1) & (dist[F].min(1).values > min_d))[:, 0]; f = F[fsel]
    xs, ys, ds = x[f], y[f], dist[f]
    wrap = (xs.max(1).values - xs.min(1).values) > w / 2                # triangle across the seam
    xs = torch.where(wrap[:, None] & (xs < w / 2), xs + w, xs)
    x0, x1 = torch.ceil(xs.min(1).values).long(), torch.floor(xs.max(1).values).long()
    y0, y1 = torch.ceil(ys.min(1).values).long().clamp(min=0), torch.floor(ys.max(1).values).long().clamp(max=h - 1)
    nx, ny = (x1 - x0 + 1).clamp(min=0), (y1 - y0 + 1).clamp(min=0); cnt = nx * ny
    big = cnt > max_bbox; dropped = int(big.sum()); cnt = torch.where(big, 0, cnt)
    zb = torch.full((h * w,), float("inf"), device=dev)
    tb = torch.full((h * w,), -1, dtype=torch.long, device=dev) if ids else None
    tid = torch.nonzero(cnt > 0)[:, 0]; cc = cnt[tid]; cs = torch.cumsum(cc, 0)

    def chunks():
        start = 0
        while start < len(tid):                                          # chunks of about CHUNK candidate pixels
            base = cs[start - 1] if start > 0 else torch.tensor(0, device=dev)
            end = int(torch.searchsorted(cs, base + CHUNK, right=True)); end = max(end, start + 1)
            t_ = tid[start:end]; n_ = cc[start:end]; rep = torch.repeat_interleave(torch.arange(len(t_), device=dev), n_)
            loc = torch.arange(int(n_.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(n_, 0) - n_, n_)
            ti = t_[rep]; px = (x0[ti] + loc % nx[ti]).float(); py = (y0[ti] + torch.div(loc, nx[ti], rounding_mode="floor")).float()
            ax, ay, bx, by, cx, cy = xs[ti, 0], ys[ti, 0], xs[ti, 1], ys[ti, 1], xs[ti, 2], ys[ti, 2]
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            l0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / den; l1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den; l2 = 1 - l0 - l1
            ins = (den.abs() > 1e-9) & (l0 >= -1e-5) & (l1 >= -1e-5) & (l2 >= -1e-5)
            dep = l0 * ds[ti, 0] + l1 * ds[ti, 1] + l2 * ds[ti, 2]
            pix = py.long() * w + torch.remainder(px.long(), w)
            yield ti[ins], pix[ins], dep[ins]
            start = end

    for _, pix, dep in chunks():
        zb.scatter_reduce_(0, pix, dep, reduce="amin")
    if ids:                                                             # second pass: the triangle that reached the minimum
        for ti, pix, dep in chunks():
            hit = dep <= zb[pix]
            tb.scatter_reduce_(0, pix[hit], fsel[ti[hit]], reduce="amax")
    S = zb.reshape(h, w).cpu().numpy(); S[~np.isfinite(S)] = 0; S = S.astype(np.float32)
    if ids:
        return S, dropped, tb.reshape(h, w).cpu().numpy()
    return S, dropped
