"""Surface depth (p3_surface.py: the fused mesh drawn into every pano) vs the pano's own depth, evaluation only
(Matterport raycasts as reference, 22 panos).

Compared at raycast hits (0.3-8 m): own depth on its valid pixels; surface depth on the same pixels; surface depth on
all pixels it covers (also where the own depth was invalid: completeness). Glass-mask pixels are left out (the raycasts
pass through glass).

usage: python tools/surface_eval.py data/T243_9Mjc534HGfP runs/A/raycast runs/seg/T243 outputs/T243_E runs/E/metrics/surface.json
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


def stats(e):
    a = np.abs(e)
    return {"n": int(len(e)), "median_cm": round(100 * float(np.median(a)), 2), "p90_cm": round(100 * float(np.percentile(a, 90)), 1),
            "within5_pct": round(100 * float((a < 0.05).mean()), 1), "over30_pct": round(100 * float((a > 0.30).mean()), 1)} if len(e) else {"n": 0}


def main(cap_dir, rc_dir, seg_dir, run, out):
    cap = load_capture(cap_dir); run = Path(run); p2 = run / "phase2"
    conv = Convention(**json.loads((run / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((p2 / "depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    acc = {k: {c: [] for c in ["all", *CLASSES]} for k in ("own", "surface_same_pixels", "surface_all_covered", "surface_where_own_invalid")}
    cov = {"own": 0, "surface": 0, "n": 0}
    for p in [q for q in cap.panos if q.sweep_id in rc and q.sweep_id in scj["params"]]:
        D, valid, _, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth")
        S = np.load(run / "surface/depth" / f"{p.sweep_id}.npz")["depth"]; h, w = D.shape
        gf = p2 / "glass" / f"{p.sweep_id}.npz"; glass = np.load(gf)["mask"] if gf.exists() else np.zeros((h, w), bool)
        hits = np.load(rc[p.sweep_id])["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        inr = (dr > 0.3) & (dr < 8) & ~glass[yi, xi]
        vo, vs = valid[yi, xi] & inr, (S[yi, xi] > 0) & inr
        sg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        sg = sg[np.clip(yi * sg.shape[0] // h, 0, sg.shape[0] - 1), np.clip(xi * sg.shape[1] // w, 0, sg.shape[1] - 1)]
        eo, es = D[yi, xi] - dr, S[yi, xi] - dr
        cov["own"] += int(vo.sum()); cov["surface"] += int(vs.sum()); cov["n"] += int(inr.sum())
        for key, m, e in (("own", vo, eo), ("surface_same_pixels", vo & vs, es), ("surface_all_covered", vs, es), ("surface_where_own_invalid", vs & ~vo, es)):
            acc[key]["all"].append(e[m])
            for c, ids in CLASSES.items():
                acc[key][c].append(e[m & np.isin(sg, ids)])
    res = {k: {c: stats(np.concatenate(v)) for c, v in d.items()} for k, d in acc.items()}
    res["coverage_pct_of_hits"] = {"own": round(100 * cov["own"] / cov["n"], 1), "surface": round(100 * cov["surface"] / cov["n"], 1)}
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(res, indent=1))
    print(f"coverage of raycast hits (0.3-8 m, glass left out): own {res['coverage_pct_of_hits']['own']} %, surface {res['coverage_pct_of_hits']['surface']} %")
    for k in acc:
        print(f"{k:26s} " + " | ".join(f"{c} {s.get('median_cm')}/{s.get('p90_cm')} cm >30 {s.get('over30_pct')}%" for c, s in res[k].items()))


if __name__ == "__main__":
    main(*sys.argv[1:6])
