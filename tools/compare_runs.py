"""Compare pipeline runs on the same capture (evaluation only: uses Matterport raycasts as reference).

Per run: metric depth of every raycast pano vs raycast distance (median / p90 |error|, signed), split by
surface class (OneFormer: floor, wall, ceiling, other) and distance; plus held-out anchor error,
neighbour-check shares, cloud and mesh size.

usage: python tools/compare_runs.py data/T243_9Mjc534HGfP runs/A/raycast runs/seg/T243 runs/compare_A_B.json A=outputs/T243 B=outputs/T243_B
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


def errors(root, cap, conv, rc_dir, seg_dir):
    root = Path(root)
    scj = json.loads((root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    per, allv = {}, {k: [] for k in CLASSES}
    alle, alld = [], []
    for f in sorted(Path(rc_dir).glob("*.npz")):
        p = next(q for q in cap.panos if q.sweep_id == f.stem)
        if p.sweep_id not in scj["params"]:
            continue
        D, valid, rays, model = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], root / "phase2/depth")
        h, w = D.shape
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        hits = np.load(f)["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt)
        xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        ok = valid[yi, xi] & (dr > 0.3) & (dr < 8)
        e = D[yi, xi][ok] - dr[ok]; sg = seg[yi, xi][ok]
        per[p.index] = {"room": p.room, "model": model, "abs_cm_median": round(100 * float(np.median(np.abs(e))), 1),
                        "abs_cm_p90": round(100 * float(np.percentile(np.abs(e), 90)), 1), "signed_cm": round(100 * float(np.median(e)), 1)}
        for k, ids in CLASSES.items():
            allv[k].append(e[np.isin(sg, ids)])
        alle.append(e); alld.append(dr[ok])
    e = np.concatenate(alle); d = np.concatenate(alld)
    summ = {"all": {"abs_cm_median": round(100 * float(np.median(np.abs(e))), 2), "abs_cm_p90": round(100 * float(np.percentile(np.abs(e), 90)), 1),
                    "within_5cm_pct": round(100 * float((np.abs(e) < 0.05).mean()), 1)}}
    for k in CLASSES:
        v = np.concatenate(allv[k])
        summ[k] = {"abs_cm_median": round(100 * float(np.median(np.abs(v))), 2), "abs_cm_p90": round(100 * float(np.percentile(np.abs(v), 90)), 1),
                   "within_5cm_pct": round(100 * float((np.abs(v) < 0.05).mean()), 1)}
    summ["by_distance_abs_cm_median"] = {f"{a}-{b} m": round(100 * float(np.median(np.abs(e[(d >= a) & (d < b)]))), 1)
                                        for a, b in [(0, 2), (2, 4), (4, 8)]}
    return summ, per


def main(cap_dir, rc_dir, seg_dir, out_json, runs):
    cap = load_capture(cap_dir)
    res = {}
    for name, root in runs:
        root = Path(root)
        conv = Convention(**json.loads((root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
        summ, per = errors(root, cap, conv, rc_dir, seg_dir)
        sc = json.loads((root / "phase2/depth_scale.json").read_text())["summary"]
        dj = root / "phase2/dense/dense.json"
        dn = json.loads(dj.read_text())["summary"] if dj.exists() else None       # scale-only variants have no fusion yet
        res[name] = {"raycast": summ, "per_pano": per, "held_out_anchor_sh2_median_pct": sc["sh2"]["rel_median_pct"],
                     "kept_rejected_unchecked_pct": [dn["kept_pct_median"], dn["rejected_pct_median"], dn["unverified_pct_median"]] if dn else [0, 0, 0],
                     "cloud_points": dn["dense_points"] if dn else 0,
                     "mesh_triangles": sum(v.get("mesh_triangles", 0) for v in dn["floors"].values()) if dn else 0,
                     "anchors_to_cloud_cm_median": dn["sparse_to_dense_cm"]["median"] if dn else None}
    Path(out_json).write_text(json.dumps(res, indent=1))
    names = [n for n, _ in runs]
    print(f"{'metric':42s}" + "".join(f"{n:>14s}" for n in names))
    def line(label, fn):
        print(f"{label:42s}" + "".join(f"{str(fn(res[n])):>14s}" for n in names))
    line("raycast |err| median / p90 (cm), all", lambda r: f"{r['raycast']['all']['abs_cm_median']} / {r['raycast']['all']['abs_cm_p90']}")
    line("  within 5 cm (%)", lambda r: r["raycast"]["all"]["within_5cm_pct"])
    for k in CLASSES:
        line(f"  {k}: median / p90 (cm)", lambda r, k=k: f"{r['raycast'][k]['abs_cm_median']} / {r['raycast'][k]['abs_cm_p90']}")
    for b in ("0-2 m", "2-4 m", "4-8 m"):
        line(f"  {b}: median (cm)", lambda r, b=b: r["raycast"]["by_distance_abs_cm_median"][b])
    line("held-out anchors sh2 median (%)", lambda r: r["held_out_anchor_sh2_median_pct"])
    line("kept / rejected / unchecked (%)", lambda r: "/".join(f"{v:.0f}" for v in r["kept_rejected_unchecked_pct"]))
    line("cloud points (M)", lambda r: round(r["cloud_points"] / 1e6, 2))
    line("mesh triangles (M)", lambda r: round(r["mesh_triangles"] / 1e6, 2))
    line("anchors -> cloud median (cm)", lambda r: r["anchors_to_cloud_cm_median"])
    print("per pano |err| median cm:", {i: tuple(res[n]["per_pano"].get(i, {}).get("abs_cm_median") for n in names) for i in sorted(res[names[0]]["per_pano"])})


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], [tuple(x.split("=", 1)) for x in a[4:]])
