"""Depth error after each correction stage, for several runs (evaluation only: Matterport raycasts as reference, 22 panos).

Stages (scripts/p2_dense.metric_depth switches; glass, villa box and depth_rules.json apply to all):
  scale      anchor scale fit (sh2) only
  scalemap   + local scale map
  planes     + plane depths
  consensus  + cross-view consensus = the pano's final own depth
  surface    fused mesh drawn into the pano (p3_surface), on all pixels it covers
Compared at raycast hits 0.3-8 m outside the glass mask, like tools/surface_eval.py.

usage: python tools/stage_compare.py data/T243_9Mjc534HGfP runs/A/raycast runs/seg/T243 runs/G/metrics/stages.json E=outputs/T243_E G=outputs/T243_G F=outputs/T243_F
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
STAGES = {"scale": dict(refine=False, planes=False), "scalemap": dict(planes=False), "planes": dict(consensus=False), "consensus": {}}


def stats(e):
    a = np.abs(e)
    return {"n": int(len(a)), "median_cm": round(100 * float(np.median(a)), 2), "p90_cm": round(100 * float(np.percentile(a, 90)), 1),
            "within5_pct": round(100 * float((a < 0.05).mean()), 1)} if len(a) else {"n": 0}


def run_errors(cap, run, rc_dir, seg_dir):
    run = Path(run); p2 = run / "phase2"
    conv = Convention(**json.loads((run / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((p2 / "depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    acc = {s: {c: [] for c in ["all", *CLASSES, "4-8 m"]} for s in [*STAGES, "surface"]}
    per = {}
    for p in [q for q in cap.panos if q.sweep_id in rc and q.sweep_id in scj["params"]]:
        sid = p.sweep_id
        gf = p2 / "glass" / f"{sid}.npz"
        hits = np.load(rc[sid])["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
        sg_full = np.load(Path(seg_dir) / f"{sid}.npz")["label"]
        per[p.index] = {"room": p.room}
        depths = {s: P2.metric_depth(p, conv, rows[p.index], scj["params"][sid], p2 / "depth", **kw)[:2] for s, kw in STAGES.items()}
        S = np.load(run / "surface/depth" / f"{sid}.npz")["depth"]
        depths["surface"] = (S, S > 0)
        h, w = S.shape
        glass = np.load(gf)["mask"] if gf.exists() else np.zeros((h, w), bool)
        x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        inr = (dr > 0.3) & (dr < 8) & ~glass[yi, xi]
        sg = sg_full[np.clip(yi * sg_full.shape[0] // h, 0, sg_full.shape[0] - 1), np.clip(xi * sg_full.shape[1] // w, 0, sg_full.shape[1] - 1)]
        for s, (D, valid) in depths.items():
            m = valid[yi, xi] & inr; e = D[yi, xi] - dr
            acc[s]["all"].append(e[m]); acc[s]["4-8 m"].append(e[m & (dr >= 4)])
            for c, ids in CLASSES.items():
                acc[s][c].append(e[m & np.isin(sg, ids)])
            per[p.index][s] = round(100 * float(np.median(np.abs(e[m]))), 1) if m.any() else None
    return {s: {c: stats(np.concatenate(v)) for c, v in d.items()} for s, d in acc.items()}, per


def main(cap_dir, rc_dir, seg_dir, out, runs):
    cap = load_capture(cap_dir); res = {}
    for name, root in runs:
        agg, per = run_errors(cap, root, rc_dir, seg_dir)
        res[name] = {"stages": agg, "per_pano": per}
        print(f"\n== {name} ({root}): median / p90 cm")
        print(f"{'stage':10s}" + "".join(f"{c:>15s}" for c in ["all", *CLASSES, "4-8 m"]))
        for s, d in agg.items():
            print(f"{s:10s}" + "".join(f"{str(d[c].get('median_cm')) + ' / ' + str(d[c].get('p90_cm')):>15s}" for c in d))
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], [tuple(x.split("=", 1)) for x in a[4:]])
