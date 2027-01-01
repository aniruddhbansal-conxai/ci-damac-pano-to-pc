"""Villa (plot) bounding box from the geometry, to cut neighbouring villas / street / roof strays (preview).

  axes     rotation that best aligns the walls: points 0.3-2.0 m above each storey, projected on a rotated axis
           pair; the angle with the peakiest projection histograms wins (walls cluster on two directions)
  sides    along each axis, from the outermost camera outwards: first strong wall line within SEARCH_M (plot
           boundary wall) -> limit = that line + WALL_M; no wall found -> outermost camera + OPEN_M
  top      densest horizontal layer 2.2-4.0 m above the highest storey (its ceiling / roof slab) + TOP_M
  bottom   lowest camera floor (outdoor areas / carport can be lower than the house) - BOTTOM_M
Writes bounds.json (axes angle, limits in the rotated frame) and floor-slice previews with the box drawn.

usage: python tools/villa_bounds.py data/T243_9Mjc534HGfP outputs/T243_D imgs/T243/D [cloud.ply (default: <run>/phase2/dense/dense.ply)]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from panopc.data import load_capture  # noqa: E402

SEARCH_M, WALL_M, OPEN_M, TOP_M, BOTTOM_M, BIN = 4.0, 0.3, 1.5, 0.3, 0.3, 0.05


def rot(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, s], [-s, c]])


def main(cap_dir, root, img_dir, cloud=None):
    cap = load_capture(cap_dir); root = Path(root); img_dir = Path(img_dir)
    P = np.asarray(o3d.io.read_point_cloud(str(cloud or root / "phase2/dense/dense.ply")).points)
    if not len(P):
        raise SystemExit(f"empty cloud: {cloud or root / 'phase2/dense/dense.ply'}")
    floors = sorted({p.floor_seq for p in cap.panos})
    level = {f: float(np.median([p.floor_point[2] for p in cap.panos if p.floor_seq == f and not p.room.startswith("Staircase")]
                                or [p.floor_point[2] for p in cap.panos if p.floor_seq == f])) for f in floors}
    band = np.zeros(len(P), bool)
    for f in floors:
        band |= (P[:, 2] > level[f] + 0.3) & (P[:, 2] < level[f] + 2.0)
    W = P[band, :2]; W = W[np.random.default_rng(0).choice(len(W), min(len(W), 400000), replace=False)]
    best = None
    for a in np.radians(np.arange(0, 90, 0.25)):
        U = W @ rot(a).T
        sc = sum(float((np.histogram(U[:, k], bins=np.arange(U[:, k].min(), U[:, k].max() + BIN, BIN))[0].astype(float) ** 2).sum()) for k in (0, 1))
        if best is None or sc > best[0]:
            best = (sc, a)
    a = best[1]; R = rot(a)
    C = np.array([p.center[:2] for p in cap.panos]) @ R.T
    U = P[band, :2] @ R.T
    lim, how = {}, {}
    for k, nm in ((0, "u"), (1, "v")):
        for side, sgn in (("min", -1), ("max", 1)):
            c0 = C[:, k].min() if sgn < 0 else C[:, k].max()
            edges = np.arange(0, SEARCH_M + BIN, BIN)
            d = sgn * (U[:, k] - c0)                                   # distance outwards from the outermost camera
            h = np.histogram(d[(d > 0) & (d < SEARCH_M)], bins=edges)[0]
            thr = max(0.25 * h.max(), np.percentile(h, 95)) if h.max() > 0 else np.inf
            strong = np.where((h >= thr) & (h >= 200))[0]
            if len(strong):
                i = strong[0]
                while i + 1 < len(h) and h[i + 1] >= thr:            # end of that wall line (its thickness)
                    i += 1
                lim[f"{nm}{side}"] = float(c0 + sgn * (edges[i + 1] + WALL_M - 0.1)); how[f"{nm}{side}"] = f"wall line at {edges[strong[0]]:.2f} m beyond the outermost camera"
            else:
                lim[f"{nm}{side}"] = float(c0 + sgn * OPEN_M); how[f"{nm}{side}"] = "no wall: outermost camera + open margin"
    top_f = max(floors); z = P[(P[:, 2] > level[top_f] + 2.2) & (P[:, 2] < level[top_f] + 4.0), 2]
    hz, ez = np.histogram(z, bins=np.arange(level[top_f] + 2.2, level[top_f] + 4.0 + BIN, BIN))
    lim["zmax"] = float(ez[int(np.argmax(hz)) + 1] + TOP_M); how["zmax"] = f"ceiling layer at {ez[int(np.argmax(hz))] - level[top_f]:.2f} m above storey {top_f}"
    lim["zmin"] = float(min(p.floor_point[2] for p in cap.panos) - BOTTOM_M); how["zmin"] = "lowest camera floor (incl. outdoor / carport) - margin"
    Uall = P[:, :2] @ R.T
    inside = (Uall[:, 0] > lim["umin"]) & (Uall[:, 0] < lim["umax"]) & (Uall[:, 1] > lim["vmin"]) & (Uall[:, 1] < lim["vmax"]) & (P[:, 2] > lim["zmin"]) & (P[:, 2] < lim["zmax"])
    out = {"axes_angle_deg": round(float(np.degrees(a)), 2), "limits_rotated_frame_m": {k: round(v, 3) for k, v in lim.items()}, "how": how,
           "size_m": [round(lim["umax"] - lim["umin"], 2), round(lim["vmax"] - lim["vmin"], 2), round(lim["zmax"] - lim["zmin"], 2)],
           "points_removed_pct": round(100 * float((~inside).mean()), 2),
           "note": "rotated frame: [u, v] = R @ [x, y], R = [[cos a, sin a], [-sin a, cos a]]; z unchanged. Edit limits to override."}
    (root / "phase2/bounds.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    # previews: storey slices in the rotated frame with the box
    S = 50                                                           # px per m
    for f in floors:
        m = (P[:, 2] > level[f] + 0.3) & (P[:, 2] < level[f] + 2.0); Q = P[m, :2] @ R.T; ins = inside[m]
        lo = np.minimum(Q.min(0), [lim["umin"], lim["vmin"]]) - 1; hi = np.maximum(Q.max(0), [lim["umax"], lim["vmax"]]) + 1
        Wd, Hd = (np.ceil((hi - lo) * S).astype(int) + 1)
        im = np.full((Hd, Wd, 3), 255, np.uint8)
        x = ((Q[:, 0] - lo[0]) * S).astype(int); y = (Hd - 1 - (Q[:, 1] - lo[1]) * S).astype(int)
        im[y[ins], x[ins]] = (60, 60, 60); im[y[~ins], x[~ins]] = (0, 0, 230)
        p0 = (int((lim["umin"] - lo[0]) * S), int(Hd - 1 - (lim["vmax"] - lo[1]) * S)); p1 = (int((lim["umax"] - lo[0]) * S), int(Hd - 1 - (lim["vmin"] - lo[1]) * S))
        cv2.rectangle(im, p0, p1, (0, 170, 0), 2)
        for p in cap.panos:
            if p.floor_seq == f:
                c = p.center[:2] @ R.T; cv2.circle(im, (int((c[0] - lo[0]) * S), int(Hd - 1 - (c[1] - lo[1]) * S)), 5, (255, 120, 0), -1)
                cv2.putText(im, f"#{p.index}", (int((c[0] - lo[0]) * S) + 6, int(Hd - 1 - (c[1] - lo[1]) * S)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 120, 0), 1)
        cv2.putText(im, f"storey {f}: green = villa box, red = points cut (0.3-2.0 m above floor), blue = cameras", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.imwrite(str(img_dir / f"29_bounds_floor{f}.png"), im)


if __name__ == "__main__":
    main(*sys.argv[1:5])
