"""Which pano's depth is off? Pairwise signed disagreement between neighbouring panos.

For pano i and neighbour j: take i's 3D points, look at them from j's camera, compare
  r = log( distance from j to i's point / j's own depth at that pixel )
r > 0: i puts the surface farther than j sees it.  r < 0: nearer (or j sees through it).
M[i, j] = median r over the shared view (|r| < 0.4, i.e. no occlusion jumps).
If pano i's scale is s_i (log), then M[i, j] ~= s_i - s_j: least squares over all pairs gives a scale
offset per pano (median = 0). A pano with a wrong scale stands out in s; a direction-dependent error
shows when the same is done per looking direction.

usage: python tools/disagreement.py data/T243_9Mjc534HGfP outputs/T243 runs/A/analysis imgs/T243 [i-j ...]
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402

S = 4
DIRS = {"down": (-90, -15), "horizon": (-15, 15), "up": (15, 90)}


def main(cap_dir, out_root, ana_dir, img_dir, pairs):
    cap = load_capture(cap_dir); out_root = Path(out_root)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((out_root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    panos = [p for p in cap.panos if p.sweep_id in scj["params"]]
    Ds, Vs, Rs = [], [], []
    for p in panos:
        D, v, r, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], out_root / "phase2/depth")
        Ds.append(D); Vs.append(v); Rs.append(r)
    h, w = Ds[0].shape
    lat = (0.5 - (np.arange(h)[::S, None] + 0.5) / h * np.ones((1, 1))) * 180
    lat = np.repeat(((0.5 - (np.arange(h)[::S] + 0.5) / h) * 180)[:, None], len(range(0, w, S)), 1)
    cen = np.array([p.center for p in panos]); n = len(panos)
    M = {d: np.full((n, n), np.nan) for d in ["all", *DIRS]}
    maps = {}
    for i, p in enumerate(panos):
        sel = Vs[i][::S, ::S]
        X = p.center + Ds[i][::S, ::S][sel][:, None] * Rs[i][::S, ::S][sel]
        L = lat[sel]
        dd = np.linalg.norm(cen - cen[i], axis=1)
        nb = np.where((dd < P2.NEIGH_RADIUS) & (np.abs(cen[:, 2] - cen[i, 2]) < P2.NEIGH_DZ) & (np.arange(n) != i))[0]
        nb = nb[np.argsort(dd[nb])][:P2.K_NEIGH]
        for j in nb:
            q = panos[j]; v = X - q.center; dq = np.linalg.norm(v, axis=1)
            x, y = ray_to_pixel(v / dq[:, None], w, h, conv, q.tilt)
            xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
            ok = Vs[j][yi, xi]
            r = np.log(dq / np.maximum(Ds[j][yi, xi], 1e-6))
            good = ok & (np.abs(r) < 0.4)
            if good.sum() > 200:
                M["all"][i, j] = np.median(r[good])
                for d, (a, b) in DIRS.items():
                    g = good & (L >= a) & (L < b)
                    if g.sum() > 100: M[d][i, j] = np.median(r[g])
            if f"{p.index}-{q.index}" in pairs:
                m = np.full(sel.shape, np.nan, np.float32); vals = np.where(good, r, np.nan); m[sel] = vals
                maps[(i, j)] = m

    def solve(Md):
        ii, jj = np.where(np.isfinite(Md))
        A = np.zeros((len(ii) + 1, n)); A[np.arange(len(ii)), ii] = 1; A[np.arange(len(ii)), jj] -= 1; A[-1] = 1
        b = np.r_[Md[ii, jj], 0]
        s, *_ = np.linalg.lstsq(A, b, rcond=None)
        resid = Md[ii, jj] - (s[ii] - s[jj])
        return s - np.median(s), float(np.median(np.abs(resid)))
    # occlusion bias: a point j cannot see reads as "i too far" in both directions of a pair;
    # half the difference of the two directions cancels it, a scale offset does not cancel
    anti = {d: np.where(np.isfinite(M[d]) & np.isfinite(M[d].T), (M[d] - M[d].T) / 2, np.nan) for d in M}
    sym = np.where(np.isfinite(M["all"]) & np.isfinite(M["all"].T), (M["all"] + M["all"].T) / 2, np.nan)
    s_all, res_all = solve(anti["all"])
    s_dir = {d: solve(anti[d])[0] for d in DIRS}
    out = {"pairs_used": int(np.isfinite(M["all"]).sum()), "occlusion_bias_pct_median": round(100 * float(np.nanmedian(sym)), 2), "residual_after_per_pano_scale_pct": round(100 * res_all, 2),
           "panos": sorted([{"index": p.index, "room": p.room, "scale_offset_pct": round(100 * float(np.expm1(s_all[i])), 1),
                             **{f"{d}_pct": round(100 * float(np.expm1(s_dir[d][i])), 1) for d in DIRS}}
                            for i, p in enumerate(panos)], key=lambda r: -abs(r["scale_offset_pct"]))}
    Path(ana_dir).mkdir(parents=True, exist_ok=True)
    (Path(ana_dir) / "disagreement.json").write_text(json.dumps(out, indent=1))

    # figure 1: matrix + per-pano offsets
    order = np.lexsort(([p.index for p in panos], [p.floor_seq for p in panos]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(20, 9), dpi=100, gridspec_kw={"width_ratios": [1, 1.3]})
    im = a1.imshow(100 * M["all"][np.ix_(order, order)], cmap="RdBu_r", vmin=-15, vmax=15)
    lab = [f"#{panos[k].index}" for k in order]
    a1.set_xticks(range(n), lab, rotation=90, fontsize=6); a1.set_yticks(range(n), lab, fontsize=6)
    a1.set_xlabel("neighbour j (camera that looks)"); a1.set_ylabel("pano i (points being checked)")
    a1.set_title("median signed disagreement (%): red = i puts surfaces farther than j sees them")
    fig.colorbar(im, ax=a1, fraction=0.04)
    so = sorted(range(n), key=lambda k: s_all[k])
    vals = [100 * np.expm1(s_all[k]) for k in so]
    a2.barh(range(n), vals, color=["tab:red" if v > 0 else "tab:blue" for v in vals])
    a2.set_yticks(range(n), [f"#{panos[k].index} {panos[k].room}" for k in so], fontsize=6)
    a2.axvline(0, color="k", lw=0.8); a2.set_xlabel("scale offset per pano (%), from all pairs")
    a2.set_title(f"which pano is off: offset that best explains the matrix (residual {100 * res_all:.1f}%)")
    fig.tight_layout(); fig.savefig(Path(img_dir) / "8_disagreement_matrix.jpg"); plt.close(fig)

    # figure 2: per-pixel signed disagreement for chosen pairs
    tiles = []
    for (i, j), m in maps.items():
        p, q = panos[i], panos[j]
        img = cv2.resize(cv2.imread(str(p.image)), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
        c = (plt.get_cmap("RdBu_r")(np.clip(np.nan_to_num(m, nan=0) / 0.3 * 0.5 + 0.5, 0, 1))[..., :3] * 255).astype(np.uint8)[..., ::-1]
        c = np.where(np.isnan(m)[..., None], (img * 0.4).astype(np.uint8), c)
        both = np.ascontiguousarray(np.hstack([img, c]))
        both = cv2.resize(both, (both.shape[1] * 2, both.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(both, (0, 0), (both.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(both, f"pano #{p.index} {p.room} checked by #{q.index}: red = #{p.index} too far, blue = too near (+-30%), dark = not seen by #{q.index}",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        tiles.append(both)
    if tiles:
        cv2.imwrite(str(Path(img_dir) / "8_disagreement_pairs.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(json.dumps({k: v for k, v in out.items() if k != "panos"}, indent=1))
    for r in out["panos"][:10]: print(r)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], set(sys.argv[5:]))
