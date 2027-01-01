"""Run E (no 3x3 depth-edge rule) vs D, evaluation only (Matterport raycasts as reference, 22 panos).

Pixels at raycast hits: valid in both runs (does E change their depth?), valid only in E (the pixels the edge rule used to
remove: recovered surface or smeared depth at real edges?), per class. Plus the neighbour-check shares and cloud / mesh
size from dense.json.

usage: python tools/edge_rule_eval.py data/T243_9Mjc534HGfP runs/A/raycast runs/seg/T243 outputs/T243_D outputs/T243_E runs/E/metrics/edge_rule.json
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

CLASSES = {"floor": (2, 8), "wall": (1,), "ceiling": (3,), "other": (0, 4, 5, 6, 7)}


def at_hits(root, p, conv, hits):
    scj = json.loads((root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    D, valid, _, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], root / "phase2/depth")
    h, w = D.shape; v = hits - p.center; dr = np.linalg.norm(v, axis=1)
    x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
    return D[yi, xi] - dr, valid[yi, xi] & (dr > 0.3) & (dr < 8), yi, xi, (h, w)


def stats(e):
    a = np.abs(e)
    return {"n": int(len(e)), "median_cm": round(100 * float(np.median(a)), 2) if len(e) else None,
            "p90_cm": round(100 * float(np.percentile(a, 90)), 1) if len(e) else None,
            "within5_pct": round(100 * float((a < 0.05).mean()), 1) if len(e) else None,
            "over30_pct": round(100 * float((a > 0.30).mean()), 1) if len(e) else None}


def main(cap_dir, rc_dir, seg_dir, d_root, e_root, out):
    cap = load_capture(cap_dir); d_root, e_root = Path(d_root), Path(e_root)
    conv = Convention(**json.loads((d_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    acc = {k: {c: [] for c in ["all", *CLASSES]} for k in ("D_all", "E_all", "both_D", "both_E", "new_E")}
    cov = {"D": 0, "E": 0, "n": 0}
    for p in [q for q in cap.panos if q.sweep_id in rc]:
        hits = np.load(rc[p.sweep_id])["hits"].astype(float)
        eD, vD, yi, xi, (h, w) = at_hits(d_root, p, conv, hits); eE, vE, _, _, _ = at_hits(e_root, p, conv, hits)
        sg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        sg = sg[np.clip(yi * sg.shape[0] // h, 0, sg.shape[0] - 1), np.clip(xi * sg.shape[1] // w, 0, sg.shape[1] - 1)]
        rng = np.linalg.norm(hits - p.center, axis=1); inr = (rng > 0.3) & (rng < 8)
        cov["D"] += int(vD.sum()); cov["E"] += int(vE.sum()); cov["n"] += int(inr.sum())
        for key, m, e in (("D_all", vD, eD), ("E_all", vE, eE), ("both_D", vD & vE, eD), ("both_E", vD & vE, eE), ("new_E", vE & ~vD, eE)):
            acc[key]["all"].append(e[m])
            for c, ids in CLASSES.items():
                acc[key][c].append(e[m & np.isin(sg, ids)])
    res = {k: {c: stats(np.concatenate(v)) for c, v in d.items()} for k, d in acc.items()}
    res["coverage_pct_of_hits_in_range"] = {"D": round(100 * cov["D"] / cov["n"], 1), "E": round(100 * cov["E"] / cov["n"], 1)}
    for name, root in (("D", d_root), ("E", e_root)):
        dj = json.loads((root / "phase2/dense/dense.json").read_text())["summary"]
        res[f"dense_{name}"] = {k: dj.get(k) for k in ("kept_pct_median", "rejected_pct_median", "unverified_pct_median", "dense_points", "mesh_triangles", "approximate_pct_median")}
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(res, indent=1))
    print(f"coverage of raycast hits (0.3-8 m): D {res['coverage_pct_of_hits_in_range']['D']} %, E {res['coverage_pct_of_hits_in_range']['E']} %")
    for k in ("D_all", "E_all", "both_D", "both_E", "new_E"):
        print(f"{k:7s} " + " | ".join(f"{c} {s['median_cm']}/{s['p90_cm']} cm, >30cm {s['over30_pct']}% (n {s['n']})" for c, s in res[k].items()))
    for name in ("D", "E"):
        print(name, res[f"dense_{name}"])


if __name__ == "__main__":
    main(*sys.argv[1:7])
