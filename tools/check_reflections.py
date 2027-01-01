"""Are anchors below the floor reflections? Height histogram + mirror test + image crops.

A reflection in a glossy floor appears as far below the floor as the real object is above it.
Mirror test: for each anchor > BELOW below the floor, look for a real anchor at the same x, y and the
mirrored height (+|dz|). Compared with a baseline that shifts x, y by 1 m (chance partners).

usage: python tools/check_reflections.py data/T243_9Mjc534HGfP outputs/T243 runs/A/analysis imgs/T243
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panopc.data import load_capture  # noqa: E402

BELOW, R_XY, R_Z = 0.10, 0.15, 0.10


def main(cap_dir, out_root, ana_dir, img_dir):
    cap = load_capture(cap_dir); P = cap.panos
    sp = np.load(Path(out_root) / "phase2/sparse.npz")
    X = sp["xyz"].astype(float); op, opn, oxy = sp["obs_point"], sp["obs_pano"], sp["obs_xy"]
    cen = np.array([p.center for p in P]); fz = np.array([p.floor_point[2] for p in P])
    # floor height for each anchor: floor point of its nearest observing camera
    d = np.linalg.norm(X[op] - cen[opn], axis=1)
    best = np.full(len(X), np.inf); cam = np.zeros(len(X), int)
    for k in np.argsort(-d):                       # last write wins = nearest
        best[op[k]] = d[k]; cam[op[k]] = opn[k]
    dz = X[:, 2] - fz[cam]
    below = dz < -BELOW; above = dz > BELOW
    tree = cKDTree(np.c_[X[above, :2], dz[above]])
    q = np.c_[X[below, :2], -dz[below]]
    def partner_rate(qq):
        n = tree.query_ball_point(qq, r=R_XY)          # xy radius, then check z separately
        hits = np.zeros(len(qq), bool); idx = np.full(len(qq), -1)
        A = np.c_[X[above, :2], dz[above]]; ia = np.where(above)[0]
        for i, lst in enumerate(n):
            if lst:
                zz = np.abs(A[lst, 2] - qq[i, 2]); j = int(np.argmin(zz))
                if zz[j] < R_Z: hits[i] = True; idx[i] = ia[lst[j]]
        return hits, idx
    hit, partner = partner_rate(q)
    rng = np.random.default_rng(0); ang = rng.uniform(0, 2 * np.pi, len(q))
    base, _ = partner_rate(q + np.c_[np.cos(ang), np.sin(ang), np.zeros(len(q))])
    stats = {"anchors": int(len(X)), "below_floor_gt_10cm": int(below.sum()),
             "with_mirror_partner_pct": round(100 * float(hit.mean()), 1),
             "chance_partner_pct_xy_shift_1m": round(100 * float(base.mean()), 1),
             "dz_of_below_anchors_cm": {"median": round(float(np.median(dz[below])) * 100, 1),
                                        "p10": round(float(np.percentile(dz[below], 10)) * 100, 1)},
             "near_floor_abs_cm": {"median": round(float(np.median(np.abs(dz[np.abs(dz) < 0.1]))) * 100, 2)},
             "rooms_of_below_anchors": {}}
    for r in [P[c].room for c in cam[below]]:
        stats["rooms_of_below_anchors"][r] = stats["rooms_of_below_anchors"].get(r, 0) + 1
    stats["rooms_of_below_anchors"] = dict(sorted(stats["rooms_of_below_anchors"].items(), key=lambda kv: -kv[1])[:10])
    Path(ana_dir).mkdir(parents=True, exist_ok=True)
    (Path(ana_dir) / "reflections.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))

    # histogram of height above floor
    fig, ax = plt.subplots(figsize=(10, 4), dpi=110)
    ax.hist(dz * 100, bins=np.arange(-300, 300, 2), color="0.5")
    ax.hist(dz[below][hit] * 100, bins=np.arange(-300, 300, 2), color="tab:red", label="below floor, with mirror partner")
    ax.set_yscale("log"); ax.axvline(-BELOW * 100, color="k", ls="--", lw=1); ax.set_xlabel("anchor height above the floor point (cm)")
    ax.set_ylabel("anchors (log)"); ax.legend(); ax.set_title("Anchor heights: floor peak at 0, reflections below it")
    fig.tight_layout(); fig.savefig(Path(img_dir) / "6_reflections_hist.jpg"); plt.close(fig)

    # crops: reflection anchor and its real partner, as seen from the same pano when possible
    order = np.argsort(sp["n_panos"][np.where(below)[0][hit]])[::-1]
    ib = np.where(below)[0][hit][order][:8]; ip = partner[hit][order][:8]
    def crop(pt, pano_pref=None):
        ks = np.where(op == pt)[0]
        k = next((kk for kk in ks if opn[kk] == pano_pref), ks[0]) if pano_pref is not None else ks[0]
        img = cv2.imread(str(P[opn[k]].image)); x, y = oxy[k]; s = 110
        c = cv2.copyMakeBorder(img, s, s, s, s, cv2.BORDER_WRAP)[int(y):int(y) + 2 * s, int(x):int(x) + 2 * s].copy()
        cv2.circle(c, (s, s), 9, (0, 0, 255), 2)
        c = cv2.resize(c, (260, 260)); return c, opn[k]
    tiles = []
    for a, b in zip(ib, ip):
        ca, pa = crop(a); cb, _ = crop(b, pa)
        for c, t in ((ca, f"reflection {dz[a]*100:.0f} cm"), (cb, f"real +{dz[b]*100:.0f} cm")):
            cv2.rectangle(c, (0, 0), (260, 26), (0, 0, 0), -1); cv2.putText(c, t, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        tiles.append(np.hstack([ca, cb, np.full((260, 12, 3), 255, np.uint8)]))
    if tiles:
        rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles) - 1, 2)]
        cv2.imwrite(str(Path(img_dir) / "6_reflections_crops.jpg"), np.vstack(rows))


if __name__ == "__main__":
    main(*sys.argv[1:5])
