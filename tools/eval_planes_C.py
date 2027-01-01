"""Version C plane overrides vs the depth before (B), on the overridden pixels only (evaluation only: raycasts).

Per source (floor, edge, anchors_line, anchors, floor_edge) and per pano: median |error| of B and C on the
same pixels, share of pixels improved, and coverage (overridden share of the class's raycast pixels).

usage: python tools/eval_planes_C.py data/T243_9Mjc534HGfP outputs/T243_C runs/A/raycast runs/seg/T243 runs/C/metrics/planes_eval.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402

SRC = {1: "floor", 2: "edge", 3: "anchors_line", 4: "anchors", 5: "floor_edge", 6: "edge_depth", 7: "glass", 8: "ceiling_edge", 9: "ceiling_anchors", 10: "ceiling_depth"}


def main(cap_dir, root, rc_dir, seg_dir, out_json):
    cap = load_capture(cap_dir); root = Path(root)
    conv = Convention(**json.loads((root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    acc = {s: [[], []] for s in SRC.values()}; per = {}; cov = {"floor": [0, 0], "wall": [0, 0]}
    for f in sorted(Path(rc_dir).glob("*.npz")):
        p = next(q for q in cap.panos if q.sweep_id == f.stem)
        D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], root / "phase2/depth", planes=False)
        h, w = D.shape
        z = np.load(root / "phase2/planes" / f"{p.sweep_id}.npz"); src = z["source"]; Dp = z["depth"].astype(np.float32)
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        hits = np.load(f)["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt)
        xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        ok = valid[yi, xi] & (dr > 0.3) & (dr < 8)
        xi, yi, dr = xi[ok], yi[ok], dr[ok]; s = src[yi, xi]; sg = seg[yi, xi]
        for cname, ids in (("floor", (2, 8)), ("wall", (1,))):
            m = np.isin(sg, ids); cov[cname][0] += int((m & (s > 0)).sum()); cov[cname][1] += int(m.sum())
        row = {}
        for k, nm in SRC.items():
            m = s == k
            if m.sum() < 30:
                continue
            eb = np.abs(D[yi[m], xi[m]] - dr[m]); ec = np.abs(Dp[yi[m], xi[m]] - dr[m])
            acc[nm][0].append(eb); acc[nm][1].append(ec)
            row[nm] = {"n": int(m.sum()), "B": round(100 * float(np.median(eb)), 1), "C": round(100 * float(np.median(ec)), 1)}
        per[p.index] = {"room": p.room, **row}
    summ = {"coverage_pct": {k: round(100 * a / max(b, 1), 1) for k, (a, b) in cov.items()}, "by_source": {}}
    for nm, (eb, ec) in acc.items():
        if eb:
            eb, ec = np.concatenate(eb), np.concatenate(ec)
            summ["by_source"][nm] = {"pixels": int(len(eb)), "B_cm_median": round(100 * float(np.median(eb)), 2), "C_cm_median": round(100 * float(np.median(ec)), 2),
                                     "B_cm_p90": round(100 * float(np.percentile(eb, 90)), 1), "C_cm_p90": round(100 * float(np.percentile(ec, 90)), 1),
                                     "pixels_improved_pct": round(100 * float((ec < eb).mean()), 1)}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps({"summary": summ, "per_pano": per}, indent=1))
    print(json.dumps(summ, indent=1))
    for i, r in per.items():
        worse = {k: v for k, v in r.items() if isinstance(v, dict) and v["C"] > v["B"] + 0.5}
        if worse:
            print(i, r["room"], worse)


if __name__ == "__main__":
    main(*sys.argv[1:6])
