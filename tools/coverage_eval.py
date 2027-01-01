"""Coverage of the optimal view against Matterport's raycasts (evaluation only: the raycast hits of 22 panos are samples
of the true surface, independent of our mesh).

Each hit (0.3-8 m from its pano, not through window glass) is looked up along its own ray: the run's decimated mesh
(views_v1/tri_status.npz) is drawn into that pano; the triangle hit at the hit's pixel gives the status (covered, margin
only, seen but lost, blind, party wall, artefact); no triangle there: mesh hole (surface our mesh does not have).
Depth errors of our mesh therefore do not count as holes. Weighted per hit (roughly uniform in angle per pano).

usage: python tools/coverage_eval.py data/T243_9Mjc534HGfP runs/A/raycast runs/seg/T243 outputs/T243_G runs/G/metrics/coverage_v1.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from panopc.data import load_capture  # noqa: E402
from panopc.raster import BIG_BBOX, draw  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402

STATUS = ["covered", "margin_only", "seen_lost", "blind", "party_wall", "artefact"]
CLASSES = {"floor": (2, 8), "wall": (1,), "ceiling": (3,), "other": (0, 4, 5, 6, 7)}


def main(cap_dir, rc_dir, seg_dir, run, out):
    cap = load_capture(cap_dir); run = Path(run)
    conv = Convention(**json.loads((run / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    z = np.load(run / "views_v1/tri_status.npz"); V, F, st = z["V"], z["F"], z["status"]
    dev = torch.device("cuda"); Vt = torch.tensor(V, dtype=torch.float32, device=dev); Ft = torch.tensor(F, dtype=torch.long, device=dev)
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    lab_all, cls_all, per = [], [], {}
    for p in [q for q in cap.panos if q.sweep_id in rc]:
        hits = np.load(rc[p.sweep_id])["hits"].astype(float); v = hits - p.center; d = np.linalg.norm(v, axis=1)
        gf = run / "phase2/glass" / f"{p.sweep_id}.npz"; seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]; h, w = seg.shape
        x, y = ray_to_pixel(v / d[:, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        ok = (d > 0.3) & (d < 8)
        if gf.exists():
            ok &= ~np.load(gf)["mask"][yi, xi]
        _, _, T = draw(Vt, Ft, p.center, conv, p.tilt, w, h, 8.5, ids=True, max_bbox=BIG_BBOX); t = T[yi[ok], xi[ok]]
        lab = np.where(t >= 0, st[np.maximum(t, 0)].astype(int), len(STATUS))
        lab_all.append(lab); cls_all.append(seg[yi[ok], xi[ok]])
        per[p.index] = {"room": p.room, "hits": int(ok.sum()), "covered_pct": round(100 * float((lab == 0).mean()), 1),
                        "mesh_hole_pct": round(100 * float((lab == len(STATUS)).mean()), 1)}
    lab = np.concatenate(lab_all); cl = np.concatenate(cls_all); names = STATUS + ["mesh_hole"]
    res = {"hits": int(len(lab)), "pct": {n: round(100 * float((lab == k).mean()), 2) for k, n in enumerate(names)},
           "by_class_pct": {c: {n: round(100 * float((lab[np.isin(cl, ids)] == k).mean()), 2) for k, n in enumerate(names)} for c, ids in CLASSES.items()},
           "per_pano": per}
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("hits", "pct", "by_class_pct")}, indent=1))
    worst = sorted(per.items(), key=lambda kv: kv[1]["covered_pct"])[:5]
    print("lowest coverage:", [(i, r["room"], r["covered_pct"], r["mesh_hole_pct"]) for i, r in worst])


if __name__ == "__main__":
    main(*sys.argv[1:6])
