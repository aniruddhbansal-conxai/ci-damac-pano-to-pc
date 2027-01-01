"""4-DoF alignment between scans: rotation about the vertical (z) + translation.

Gravity is shared by all scans (z up, tilt calibrated per pano), so only yaw
and x, y, z are unknown. Every transform here is a 4x4 matrix T with
X_target = T @ X_source.

  fit_4dof          closed-form weighted least squares from 3D-3D pairs
  ransac_4dof       2-point RANSAC (pair-consistency prefilter, MSAC score)
  refine_rays       minimise angles between source rays and target points
  fpfh, match_features, global_fpfh   global registration of two clouds
  icp_4dof          robust point-to-plane ICP, 4 unknowns, shrinking radius
"""
from __future__ import annotations

import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


def rz(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def make_T(theta: float, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rz(theta), t
    return T


def yaw_of(T: np.ndarray) -> float:
    return float(np.arctan2(T[1, 0], T[0, 0]))


def apply(T: np.ndarray, X: np.ndarray) -> np.ndarray:
    return X @ T[:3, :3].T + T[:3, 3]


def fit_4dof(P: np.ndarray, Q: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """T minimising sum w |Rz P + t - Q|^2."""
    w = np.ones(len(P)) if w is None else w
    w = w / w.sum()
    pc, qc = w @ P, w @ Q
    p, q = P - pc, Q - qc
    a = w @ (p[:, 0] * q[:, 0] + p[:, 1] * q[:, 1])
    b = w @ (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])
    th = np.arctan2(b, a)
    return make_T(th, qc - rz(th) @ pc)


def ransac_4dof(P, Q, thresh=0.1, iters=20000, score_subset=4000, rng=None, min_sep=0.3):
    """2-point RANSAC on 3D-3D pairs P[i] <-> Q[i]. Returns (T, inlier mask) or (None, None)."""
    rng = np.random.default_rng(0) if rng is None else rng
    n = len(P)
    if n < 3:
        return None, None
    i, j = rng.integers(0, n, iters), rng.integers(0, n, iters)
    dp, dq = P[j] - P[i], Q[j] - Q[i]
    hp, hq = np.hypot(dp[:, 0], dp[:, 1]), np.hypot(dq[:, 0], dq[:, 1])
    ok = (i != j) & (hp > min_sep) & (np.abs(hp - hq) < 2 * thresh) & (np.abs(dp[:, 2] - dq[:, 2]) < 2 * thresh)
    i, j, dp, dq = i[ok], j[ok], dp[ok], dq[ok]
    if not len(i):
        return None, None
    th = np.arctan2(dq[:, 1], dq[:, 0]) - np.arctan2(dp[:, 1], dp[:, 0])
    c, s = np.cos(th), np.sin(th)
    pm, qm = (P[i] + P[j]) / 2, (Q[i] + Q[j]) / 2
    t = qm - np.stack([c * pm[:, 0] - s * pm[:, 1], s * pm[:, 0] + c * pm[:, 1], pm[:, 2]], 1)

    def score(idx, hyp):
        x, y, z = P[idx, 0], P[idx, 1], P[idx, 2]
        out = np.empty(len(hyp))
        for k0 in range(0, len(hyp), 256):
            h = hyp[k0:k0 + 256]
            cx, sx = c[h][:, None], s[h][:, None]
            r2 = ((cx * x - sx * y + t[h, 0:1] - Q[idx, 0]) ** 2 + (sx * x + cx * y + t[h, 1:2] - Q[idx, 1]) ** 2
                  + (z + t[h, 2:3] - Q[idx, 2]) ** 2)
            out[k0:k0 + 256] = np.minimum(r2, thresh ** 2).sum(1)
        return out

    sub = rng.choice(n, min(n, score_subset), replace=False)
    sc = score(sub, np.arange(len(th)))
    top = np.argsort(sc)[:20]
    best = top[np.argmin(score(np.arange(n), top))]
    T = make_T(th[best], t[best])
    for _ in range(5):
        inl = np.linalg.norm(apply(T, P) - Q, axis=1) < thresh
        if inl.sum() < 3:
            return None, None
        T = fit_4dof(P[inl], Q[inl])
    inl = np.linalg.norm(apply(T, P) - Q, axis=1) < thresh
    return T, inl


def ray_residuals(x, origins, dirs, X):
    """Angular residual (rad, 3 components of the cross product) of target
    points X seen along source rays (origins, dirs), source -> target by x = (theta, t)."""
    R = rz(x[0])
    o = origins @ R.T + x[1:4]
    d = dirs @ R.T
    v = X - o
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return np.cross(d, v).ravel()


def refine_rays(T0, origins, dirs, X, thresh_deg=0.3, rounds=3):
    """Refine T so source rays point at target points; inliers by angle."""
    x = np.array([yaw_of(T0), *T0[:3, 3]])
    inl = None
    for _ in range(rounds):
        ang = np.degrees(np.linalg.norm(ray_residuals(x, origins, dirs, X).reshape(-1, 3), axis=1))
        inl = ang < thresh_deg * 3
        if inl.sum() < 6:
            return None, None, None
        r = least_squares(ray_residuals, x, args=(origins[inl], dirs[inl], X[inl]), loss="soft_l1",
                          f_scale=np.radians(thresh_deg), x_scale=[1e-3, 1e-2, 1e-2, 1e-2])
        x = r.x
    ang = np.degrees(np.linalg.norm(ray_residuals(x, origins, dirs, X).reshape(-1, 3), axis=1))
    return make_T(x[0], x[1:4]), ang < thresh_deg, ang


# ---------------------------------------------------------------- clouds

def prep(pc: o3d.geometry.PointCloud, voxel: float, normal_radius: float):
    d = pc.voxel_down_sample(voxel)
    d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=40))
    return d


def fpfh(pc: o3d.geometry.PointCloud, radius: float) -> np.ndarray:
    f = o3d.pipelines.registration.compute_fpfh_feature(pc, o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=100))
    return np.asarray(f.data).T.astype(np.float32)


def match_features(fa: np.ndarray, fb: np.ndarray, device="cuda", chunk=4096):
    """Mutual nearest neighbours in feature space -> (ia, ib)."""
    import torch
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    A, B = torch.from_numpy(fa).to(dev), torch.from_numpy(fb).to(dev)

    def nn(X, Y):
        out = torch.empty(len(X), dtype=torch.long, device=dev)
        for k in range(0, len(X), chunk):
            out[k:k + chunk] = torch.cdist(X[k:k + chunk], Y).argmin(1)
        return out

    ab, ba = nn(A, B), nn(B, A)
    ia = torch.arange(len(A), device=dev)
    mutual = ba[ab] == ia
    return ia[mutual].cpu().numpy(), ab[mutual].cpu().numpy()


def global_fpfh(src, tgt, voxel=0.08, thresh=0.15, iters=100000, rng=None):
    """FPFH + 4-DoF RANSAC. src/tgt: Open3D clouds (any density)."""
    s, t = prep(src, voxel, 2.5 * voxel), prep(tgt, voxel, 2.5 * voxel)
    fs, ft = fpfh(s, 6 * voxel), fpfh(t, 6 * voxel)
    i, j = match_features(fs, ft)
    P, Q = np.asarray(s.points)[i], np.asarray(t.points)[j]
    T, inl = ransac_4dof(P, Q, thresh=thresh, iters=iters, rng=rng, min_sep=1.0)
    info = {"points_src": len(s.points), "points_tgt": len(t.points), "matches": int(len(i)),
            "inliers": int(inl.sum()) if inl is not None else 0}
    return T, info


def _raster(xy, res, lo, shape):
    img = np.zeros(shape, np.float32)
    ij = np.floor((xy - lo) / res).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[1]) & (ij[:, 1] < shape[0])
    np.add.at(img, (ij[ok, 1], ij[ok, 0]), 1)
    return np.log1p(img)


def _xcorr_peak(a, b):
    """Best integer shift s (rows, cols) maximising sum a[x] * b[x - s], and its score."""
    H, W = a.shape[0] + b.shape[0], a.shape[1] + b.shape[1]
    c = np.fft.irfft2(np.fft.rfft2(a, (H, W)) * np.conj(np.fft.rfft2(b, (H, W))), (H, W))
    k = np.unravel_index(np.argmax(c), c.shape)
    s = [k[0] if k[0] < a.shape[0] else k[0] - H, k[1] if k[1] < a.shape[1] else k[1] - W]
    return s, float(c[k])


def _xy_search(ws, wt, yaws_deg, res):
    """For each yaw: rotate source wall points about the origin, find the xy
    shift by FFT cross-correlation of wall-density images."""
    lo_t = wt.min(0) - 1.0
    shape_t = tuple((np.ceil((wt.max(0) + 1.0 - lo_t) / res).astype(int) + 1)[::-1])
    It = _raster(wt, res, lo_t, shape_t)
    out = []
    for y in yaws_deg:
        R = rz(np.radians(y))[:2, :2]
        p = ws @ R.T
        lo_s = p.min(0) - 1.0
        shape_s = tuple((np.ceil((p.max(0) + 1.0 - lo_s) / res).astype(int) + 1)[::-1])
        (dr, dc), sc = _xcorr_peak(It, _raster(p, res, lo_s, shape_s))
        out.append((sc, y, lo_t + np.array([dc, dr]) * res - lo_s))       # t_xy: p + t lands on target
    return out


def global_wallmap(src, tgt, n_candidates=4, coarse=(0.10, 2.0), fine=(0.05, 0.25)):
    """Global 4-DoF registration for buildings: walls (horizontal normals) as
    top-down density images, exhaustive yaw search with FFT correlation for xy,
    vertical offset from floor/ceiling height histograms.
    Returns candidate transforms, best first, and info."""
    s, t = prep(src, 0.05, 0.15), prep(tgt, 0.05, 0.15)
    ps, pt = np.asarray(s.points), np.asarray(t.points)
    ns, nt = np.asarray(s.normals), np.asarray(t.normals)
    ws, wt = ps[np.abs(ns[:, 2]) < 0.3, :2], pt[np.abs(nt[:, 2]) < 0.3, :2]
    # vertical: correlate heights of horizontal surfaces (2 cm bins)
    hs, ht = ps[np.abs(ns[:, 2]) > 0.9, 2], pt[np.abs(nt[:, 2]) > 0.9, 2]
    lo, hi = min(hs.min(), ht.min()) - 1, max(hs.max(), ht.max()) + 1
    bins = np.arange(lo, hi, 0.02)
    a, b = np.histogram(ht, bins)[0].astype(float), np.histogram(hs, bins)[0].astype(float)
    c = np.correlate(np.log1p(a), np.log1p(b), "full")
    dz = (np.argmax(c) - (len(b) - 1)) * 0.02
    # coarse yaw sweep, keep separated peaks, refine each
    res_c, step_c = coarse
    cand = sorted(_xy_search(ws, wt, np.arange(0, 360, step_c), res_c), key=lambda x: -x[0])
    picked = []
    for sc, y, txy in cand:
        if all(abs((y - q + 180) % 360 - 180) > 10 for _, q, _ in picked):
            picked.append((sc, y, txy))
        if len(picked) == n_candidates:
            break
    res_f, step_f = fine
    out = []
    for sc, y, _ in picked:
        best = max(_xy_search(ws, wt, np.arange(y - step_c, y + step_c + 1e-9, step_f), res_f), key=lambda x: x[0])
        out.append((best[0], make_T(np.radians(best[1]), [best[2][0], best[2][1], dz])))
    out.sort(key=lambda x: -x[0])
    info = {"wall_points_src": int(len(ws)), "wall_points_tgt": int(len(wt)), "dz": round(float(dz), 3),
            "candidates": [round(x[0], 1) for x in out]}
    return [T for _, T in out], info


def icp_4dof(src_pts, tgt_pts, tgt_normals, T0, radii=(0.3, 0.15, 0.08, 0.04, 0.03), iters=15, huber=0.01):
    """Robust point-to-plane ICP over yaw + t. Returns (T, info)."""
    tree = cKDTree(tgt_pts)
    T = T0.copy()
    info = {}
    for rad in radii:
        for _ in range(iters):
            S = apply(T, src_pts)
            d, k = tree.query(S, distance_upper_bound=rad)
            m = np.isfinite(d)
            if m.sum() < 100:
                return T, {"fail": f"too few correspondences at {rad} m"}
            s, q, n = S[m], tgt_pts[k[m]], tgt_normals[k[m]]
            c = s.mean(0)
            r = ((s - q) * n).sum(1)
            w = np.where(np.abs(r) < huber, 1.0, huber / np.abs(r))
            J = np.stack([n[:, 0] * -(s[:, 1] - c[1]) + n[:, 1] * (s[:, 0] - c[0]), n[:, 0], n[:, 1], n[:, 2]], 1)
            H = (J * w[:, None]).T @ J + 1e-9 * np.eye(4)
            dx = -np.linalg.solve(H, (J * w[:, None]).T @ r)
            D = np.eye(4)
            D[:3, :3] = rz(dx[0])
            D[:3, 3] = c - rz(dx[0]) @ c + dx[1:4]
            T = D @ T
            if abs(dx[0]) < 1e-7 and np.linalg.norm(dx[1:]) < 1e-5:
                break
        info = {"radius": rad, "pairs": int(m.sum()), "rms_cm": round(100 * float(np.sqrt(np.mean(r ** 2))), 3),
                "inlier_frac": round(float(m.mean()), 3)}
    return T, info
