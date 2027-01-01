"""Phase 2.1: sparse 3D points of one capture, triangulated with Matterport poses.

1. Extract SuperPoint keypoints per pano (12 perspective views).
2. Match pano pairs: walk-graph neighbours + any pano within PAIR_RADIUS_M.
3. Keep matches consistent with the KNOWN poses + calibrated ray model
   (epipolar error < EPI_PX, both depths in front and < MAX_DEPTH_M).
4. Chain matches into tracks (connected components over keypoints).
5. Triangulate each track from all its rays (linear, then drop observations
   with angular error > OBS_PX, twice).

Outputs (outputs/<capture>/phase2/):
  sparse.npz   points (xyz, rgb, n_obs, n_panos, err_px, parallax_deg) and
               observations (point, pano index, keypoint id, x, y, err_px)
  keypoints.npz  per-pano keypoint equirect coords (ids index into these)
  sparse.ply   coloured points
  sparse.json  statistics

Version C v2 options (defaults = B):
  --raw PATH            raw keypoint / match cache (default <out>/phase2/raw_matches.npz); a new cache also
                        stores keypoint detection scores (ks_<i>) and match confidences (c_<pair>)
  --min-kp-score S      drop matches whose keypoint (either side) has a SuperPoint score below S
  --min-conf C          drop matches with LightGlue confidence below C
  --blur S              (new cache only) Gaussian blur of the equirect, sigma S px, before detection
  --min-contrast T      (new cache only) drop keypoints in views where local contrast < T before the quota

usage: python scripts/p2_sparse.py data/T243_9Mjc534HGfP outputs/T243 [options]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panopc.data import load_capture  # noqa: E402
from panopc.features import Matcher  # noqa: E402
from panopc.sphere import Convention, pixel_to_ray  # noqa: E402

PAIR_RADIUS_M = 4.5
EPI_PX = 3.0
OBS_PX = 3.0
MAX_DEPTH_M = 25.0
MIN_PARALLAX_DEG = 2.0


def pano_pairs(cap):
    ids = cap.by_id()
    pairs = set(cap.neighbor_pairs())
    P = cap.panos
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            if P[i].floor_seq == P[j].floor_seq and np.linalg.norm(P[i].center - P[j].center) < PAIR_RADIUS_M:
                pairs.add(tuple(sorted((P[i].sweep_id, P[j].sweep_id))))
    return sorted(pairs)


def verify_known_pose(A, B, xa, xb, W, H, conv):
    ra = pixel_to_ray(xa[:, 0], xa[:, 1], W, H, conv, A.tilt)
    rb = pixel_to_ray(xb[:, 0], xb[:, 1], W, H, conv, B.tilt)
    t = B.center - A.center
    n = np.cross(t, ra)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    epi = np.abs(np.degrees(np.arcsin(np.clip((n * rb).sum(1), -1, 1)))) * W / 360
    a, b, c = 1.0, (ra * rb).sum(1), 1.0
    d, e = ra @ t, rb @ t
    den = a * c - b * b + 1e-12
    sA, sB = (d * c - b * e) / den, (b * d - a * e) / den
    return (epi < EPI_PX) & (sA > 0.2) & (sB > 0.2) & (sA < MAX_DEPTH_M) & (sB < MAX_DEPTH_M)


def triangulate_tracks(track, origin, ray, n_tracks):
    """Least-squares point closest to all rays of each track (batched)."""
    P = np.eye(3)[None] - ray[:, :, None] * ray[:, None, :]          # (N,3,3)
    A = np.zeros((n_tracks, 3, 3))
    b = np.zeros((n_tracks, 3))
    np.add.at(A, track, P)
    np.add.at(b, track, np.einsum("nij,nj->ni", P, origin))
    A += 1e-9 * np.eye(3)[None]
    return np.linalg.solve(A, b[..., None])[..., 0]


def main(capture_dir, out_root, raw_path=None, min_kp_score=0.0, min_conf=0.0, blur=0.0, min_contrast=0.0):
    cap = load_capture(capture_dir)
    ids = cap.by_id()
    col = {p.sweep_id: i for i, p in enumerate(cap.panos)}
    out_root = Path(out_root)
    out = out_root / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    conv = Convention(**json.loads((out_root / "phase1" / "calibration.json").read_text())["calibrated"]["convention"])

    pairs = pano_pairs(cap)
    raw_path = Path(raw_path) if raw_path else out / "raw_matches.npz"
    ks, rconf = None, None
    if raw_path.exists():
        z = np.load(raw_path)
        kxy = [z[f"kp_{i}"] for i in range(len(cap.panos))]
        raw = {k: z[k] for k in z.files if "__" in k and not k.startswith("c_")}
        if "ks_0" in z.files:
            ks = [z[f"ks_{i}"] for i in range(len(cap.panos))]
            rconf = {k: z[f"c_{k}"] for k in raw}
        W, H = int(z["width"]), int(z["height"])
    else:
        M = Matcher("cuda", blur_sigma=blur, min_contrast=min_contrast)
        feats = {p.sweep_id: M.extract(p.image) for p in tqdm(cap.panos, desc="extract")}
        W, H = next(iter(feats.values())).size
        kxy = [feats[p.sweep_id].xy for p in cap.panos]
        ks = [feats[p.sweep_id].scores for p in cap.panos]
        mm = {f"{a}__{b}": M.match(feats[a], feats[b], with_scores=True) for a, b in tqdm(pairs, desc="match")}
        raw = {k: v[0] for k, v in mm.items()}; rconf = {k: v[1] for k, v in mm.items()}
        np.savez_compressed(raw_path, width=W, height=H, **raw, **{f"c_{k}": v for k, v in rconf.items()},
                            **{f"kp_{i}": kxy[i] for i in range(len(cap.panos))},
                            **{f"ks_{i}": ks[i] for i in range(len(cap.panos))})
    if (min_kp_score > 0 or min_conf > 0) and ks is None:
        raise SystemExit("--min-kp-score / --min-conf need a cache with scores (a new --raw path)")
    n_before = sum(len(m) for m in raw.values())
    for key in list(raw):
        a, b = key.split("__"); m = raw[key]
        if not len(m):
            continue
        ok = np.ones(len(m), bool)
        if min_kp_score > 0:
            ok &= (ks[col[a]][m[:, 0]] >= min_kp_score) & (ks[col[b]][m[:, 1]] >= min_kp_score)
        if min_conf > 0:
            ok &= rconf[key] >= min_conf
        raw[key] = m[ok]
    n_after = sum(len(m) for m in raw.values())
    np.savez_compressed(out / "keypoints.npz", **{p.sweep_id: kxy[col[p.sweep_id]] for p in cap.panos})

    # 3. verify with known poses
    offs = np.cumsum([0] + [len(k) for k in kxy])
    edges, n_raw, pair_stats = [], 0, []
    for key, m in raw.items():
        a, b = key.split("__")
        ia, ib = col[a], col[b]
        n_raw += len(m)
        if not len(m):
            continue
        ok = verify_known_pose(ids[a], ids[b], kxy[ia][m[:, 0]], kxy[ib][m[:, 1]], W, H, conv)
        pair_stats.append((ids[a].index, ids[b].index, len(m), int(ok.sum())))
        edges.append(np.stack([m[ok, 0] + offs[ia], m[ok, 1] + offs[ib]], 1))
    edges = np.vstack(edges)

    # 4. tracks
    N = offs[-1]
    g = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(N, N))
    n_comp, label = connected_components(g, directed=False)
    used = np.unique(edges)
    track = label[used]
    _, track = np.unique(track, return_inverse=True)
    pano_of = np.searchsorted(offs, used, side="right") - 1
    kid = used - offs[pano_of]
    xy = np.concatenate(kxy)[used]  # global id = offs[pano] + keypoint id
    centers = np.stack([p.center for p in cap.panos])
    rays = np.zeros((len(used), 3))
    for p in range(len(cap.panos)):
        s = pano_of == p
        rays[s] = pixel_to_ray(xy[s, 0], xy[s, 1], W, H, conv, cap.panos[p].tilt)
    origin = centers[pano_of]

    # 5. triangulate, reject bad observations, repeat
    keep = np.ones(len(used), bool)
    px = W / 360.0
    for _ in range(3):
        t_ids, t_inv = np.unique(track[keep], return_inverse=True)
        X = np.full((track.max() + 1, 3), np.nan)
        X[t_ids] = triangulate_tracks(t_inv, origin[keep], rays[keep], len(t_ids))
        v = X[track] - origin
        depth = (v * rays).sum(1)
        cosang = depth / (np.linalg.norm(v, axis=1) + 1e-12)
        err = np.degrees(np.arccos(np.clip(cosang, -1, 1))) * px
        keep = keep & (err < OBS_PX) & (depth > 0.2)
    # points need observations from >= 2 panos and enough parallax
    t_keep = np.unique(track[keep])
    n_pan = np.zeros(track.max() + 1, int)
    for t in [track[keep]]:
        pairs_tp = np.unique(np.stack([t, pano_of[keep]], 1), axis=0)
        np.add.at(n_pan, pairs_tp[:, 0], 1)
    # max parallax per track: angle between ray to the most separated pano centres (approx: vs mean ray)
    v = X[track] - origin
    vn = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
    mean_dir = np.zeros((track.max() + 1, 3))
    np.add.at(mean_dir, track[keep], vn[keep])
    mean_dir /= np.linalg.norm(mean_dir, axis=1, keepdims=True) + 1e-12
    dev = np.degrees(np.arccos(np.clip((vn * mean_dir[track]).sum(1), -1, 1)))
    par = np.zeros(track.max() + 1)
    np.maximum.at(par, track[keep], 2 * dev[keep])
    good_t = np.zeros(track.max() + 1, bool)
    good_t[t_keep] = True
    good_t &= (n_pan >= 2) & (par >= MIN_PARALLAX_DEG) & np.isfinite(X).all(1)

    obs = keep & good_t[track]
    remap = -np.ones(track.max() + 1, int)
    remap[np.where(good_t)[0]] = np.arange(good_t.sum())
    pts = X[good_t]
    n_obs = np.bincount(remap[track[obs]], minlength=len(pts))
    err_pt = np.zeros(len(pts))
    np.maximum.at(err_pt, remap[track[obs]], err[obs])

    # colour from the first observation
    rgb = np.zeros((len(pts), 3), np.uint8)
    first = {}
    for i in np.where(obs)[0]:
        first.setdefault(remap[track[i]], i)
    by_pano = {}
    for pt, i in first.items():
        by_pano.setdefault(pano_of[i], []).append((pt, i))
    for p, lst in by_pano.items():
        img = cv2.imread(str(cap.panos[p].image))
        for pt, i in lst:
            x, y = int(xy[i, 0]) % W, int(np.clip(xy[i, 1], 0, H - 1))
            rgb[pt] = img[y, x, ::-1]

    np.savez_compressed(
        out / "sparse.npz", xyz=pts.astype(np.float32), rgb=rgb, n_obs=n_obs, n_panos=n_pan[good_t],
        err_px=err_pt.astype(np.float32), parallax_deg=par[good_t].astype(np.float32),
        obs_point=remap[track[obs]], obs_pano=pano_of[obs], obs_kp=kid[obs],
        obs_xy=xy[obs].astype(np.float32), obs_err_px=err[obs].astype(np.float32),
        pano_ids=np.array([p.sweep_id for p in cap.panos]))
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pc.colors = o3d.utility.Vector3dVector(rgb / 255.0)
    o3d.io.write_point_cloud(str(out / "sparse.ply"), pc)

    e_obs = err[obs]
    per_pano = []
    for p, pano in enumerate(cap.panos):
        s = obs & (pano_of == p)
        per_pano.append({"index": pano.index, "room": pano.room, "obs": int(s.sum()),
                         "median_err_px": round(float(np.median(err[s])), 3) if s.any() else None})
    weak = sorted([r for r in per_pano if r["obs"] < 300], key=lambda r: r["obs"])
    stats = {
        "capture": cap.name, "pano_pairs": len(pairs), "raw_matches": int(n_raw),
        "options": {"raw": str(raw_path), "min_kp_score": min_kp_score, "min_conf": min_conf, "blur": blur, "min_contrast": min_contrast,
                    "matches_before_options": int(n_before), "matches_after_options": int(n_after)},
        "verified_matches": int(len(edges)), "verified_frac": round(len(edges) / max(n_raw, 1), 3),
        "points": int(len(pts)), "observations": int(obs.sum()),
        "track_len": {"median": float(np.median(n_obs)), "p90": float(np.percentile(n_obs, 90)),
                      "max": int(n_obs.max()), "hist_2_3_4_5_6+": [int((n_obs == k).sum()) for k in (2, 3, 4, 5)] + [int((n_obs >= 6).sum())]},
        "panos_per_point": {"median": float(np.median(n_pan[good_t])), "max": int(n_pan[good_t].max())},
        "reproj_err_px": {"median": float(np.median(e_obs)), "p90": float(np.percentile(e_obs, 90)),
                          "frac_lt_1px": float((e_obs < 1).mean())},
        "parallax_deg": {"median": float(np.median(par[good_t])), "p10": float(np.percentile(par[good_t], 10))},
        "bbox_min": pts.min(0).round(2).tolist(), "bbox_max": pts.max(0).round(2).tolist(),
        "weak_panos_lt_300_obs": weak,
        "worst_pairs_by_verified_frac": [
            {"a": a, "b": b, "raw": r, "verified": v} for a, b, r, v in
            sorted([s for s in pair_stats if s[2] >= 100], key=lambda s: s[3] / s[2])[:8]],
    }
    (out / "sparse.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "weak_panos_lt_300_obs"}, indent=1))
    print("weak panos:", [(r["index"], r["room"], r["obs"]) for r in weak])


if __name__ == "__main__":
    a = sys.argv[1:]

    def opt(name, default, cast):
        return cast(a[a.index(name) + 1]) if name in a else default

    main(a[0], a[1], raw_path=opt("--raw", None, str), min_kp_score=opt("--min-kp-score", 0.0, float),
         min_conf=opt("--min-conf", 0.0, float), blur=opt("--blur", 0.0, float), min_contrast=opt("--min-contrast", 0.0, float))
