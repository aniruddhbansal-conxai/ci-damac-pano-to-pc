"""Depth-model test, steps 0 / 3 / 4 (pano-pc env).

  python tools/depth_models/eval.py index data/T243_9Mjc534HGfP           -> outputs/depth_models/panos.json, raycast_sweeps.txt
  python tools/depth_models/eval.py run data/T243_9Mjc534HGfP model ...   -> merge raw view depth to 360 deg, evaluate

Merge (raw -> merged/<sweep>.npz, dist float32 (960, 1920), the layout of phase2/depth):
  da2      already a 360 deg map
  'moge'   MoGe's own merge (log-depth gradients, panopc.depth) -> only the predictor differs from MoGe-2
  'world'  direct: each pano pixel -> world ray -> every view seeing it, log distance blended with weight cos^8 to the view
           axis, NO per-view rescaling (the model's own consistency is what is tested); overlap disagreement is reported

Evaluation on the panos with Matterport raycasts (evaluation only, never in the pipeline):
  shape   one scale per pano (median log ratio to the raycast distance), then |error| by class (seg labels) and 4-8 m
  scale   the fitted scale itself: 1.0 = metric (only meaningful for da3multi, the others are scale-free)
  pairs   neighbouring raycast panos (same storey, < 4 m): pano A's points (A's scale) seen from B vs B's depth (B's scale),
          |difference| where both see the same surface (< 0.5 m apart): cross-view agreement, the cause of thickness
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "third_party/MoGe"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, pixel_to_ray, ray_to_pixel  # noqa: E402

DM = ROOT / "outputs/depth_models"
W, H = 1920, 960
CLASSES = {"floor": (2, 8), "wall": (1,), "ceiling": (3,), "other": (0, 4, 5, 6, 7)}
RC = ROOT / "runs/A/raycast"
SEG = ROOT / "runs/seg/T243"
PIPELINE_DEPTH = {"moge2": "outputs/T243/phase2/depth", "moge1": "outputs/T243_moge1/phase2/depth"}   # MoGe-1: Ruicheng/moge-vitl (MIT)


def index(cap_dir):
    cap = load_capture(cap_dir)
    (DM / "panos.json").write_text(json.dumps({p.sweep_id: {"image": str(p.image), "c": [float(v) for v in p.center], "floor": int(p.floor_seq)}
                                               for p in cap.panos}))
    rc = sorted(f.stem for f in RC.glob("*.npz")); (DM / "raycast_sweeps.txt").write_text("\n".join(rc))
    print(f"{len(cap.panos)} panos, {len(rc)} with raycasts")


def views_dir(model):
    """<model>_f<fov>n<n>: the narrower view set of split.py; else MoGe's 12 views (same rule as predict.py)."""
    tag = next((t for t in model.split("_")[1:] if t.startswith("f") and "n" in t), None)
    return DM / (f"views_{tag}" if tag else "views")


def merge_world(dist, z, conv, tilt):
    x, y = np.meshgrid(np.arange(W), np.arange(H)); d = pixel_to_ray(x.ravel(), y.ravel(), W, H, conv, tilt)
    num = np.zeros(len(d)); den = np.zeros(len(d)); logs = []
    res = dist.shape[1]
    for i in range(len(dist)):
        R, K = z["w2c"][i, :3, :3], z["K"][i]; c = d @ R.T; ok = c[:, 2] > 1e-3
        u = K[0, 0] * c[:, 0] / np.where(ok, c[:, 2], 1) + K[0, 2]; v = K[1, 1] * c[:, 1] / np.where(ok, c[:, 2], 1) + K[1, 2]
        ok &= (u >= 0) & (u <= res - 1) & (v >= 0) & (v <= res - 1)
        ld = cv2.remap(np.log(np.maximum(dist[i], 1e-4)).astype(np.float32), u.reshape(H, W).astype(np.float32), v.reshape(H, W).astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        w = np.where(ok, (c[:, 2] / np.linalg.norm(c, axis=1)) ** 8, 0)
        num += w * ld; den += w; logs.append(np.where(ok, ld, np.nan))
    L = np.stack(logs); n = np.isfinite(L).sum(0); m = np.nanmean(np.where(n >= 2, L, np.nan), 0)
    over = np.nanmedian(np.abs(L - m)[:, n >= 2]) if (n >= 2).any() else np.nan     # overlap disagreement (log)
    return np.exp(num / np.maximum(den, 1e-12)).reshape(H, W).astype(np.float32), float(over)


def merged(model, s, conv, tilt):
    if model in PIPELINE_DEPTH:                                     # depth already made by scripts/p2_depth.py
        return np.load(ROOT / PIPELINE_DEPTH[model] / f"{s}.npz")["dist"].astype(np.float32), None
    f = DM / model / "merged" / f"{s}.npz"
    if f.exists():
        q = np.load(f); return q["dist"], float(q["overlap"])
    raw = np.load(DM / model / "raw" / f"{s}.npz"); dist = raw["dist"]; over = np.nan
    if dist.ndim == 2:
        D = cv2.resize(dist, (W, H), interpolation=cv2.INTER_LINEAR) if dist.shape != (H, W) else dist
    elif str(raw["frame"]) == "moge":
        from moge.utils.panorama import merge_panorama_depth
        z = np.load(views_dir(model) / f"{s}.npz")
        D, _ = merge_panorama_depth(W, H, list(dist), [np.ones_like(q, bool) for q in dist], list(z["extr"]), list(z["intr"]))
    else:
        D, over = merge_world(dist, np.load(views_dir(model) / f"{s}.npz"), conv, tilt)
    f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, dist=D.astype(np.float32), overlap=over)
    return D.astype(np.float32), over


def run(cap_dir, *models):
    cap = load_capture(cap_dir); by = {p.sweep_id: p for p in cap.panos}
    conv = Convention(**json.loads((ROOT / "outputs/T243/phase1/calibration.json").read_text())["calibrated"]["convention"])
    sweeps = (DM / "raycast_sweeps.txt").read_text().split(); out = {}
    x, y = np.meshgrid(np.arange(0, W, 4), np.arange(0, H, 4)); xs, ys = x.ravel(), y.ravel()
    for model in models:
        E, Dd, cls, scales, overs, pts = [], [], {k: [] for k in CLASSES}, {}, [], {}
        for s in sweeps:
            p = by[s]; D, over = merged(model, s, conv, p.tilt); overs.append(over)
            hits = np.load(RC / f"{s}.npz")["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
            px, py = ray_to_pixel(v / dr[:, None], W, H, conv, p.tilt); xi, yi = np.round(px).astype(int) % W, np.clip(np.round(py).astype(int), 0, H - 1)
            d = D[yi, xi]; ok = (dr > 0.3) & (dr < 8) & np.isfinite(d) & (d > 0)
            sc = float(np.exp(np.median(np.log(dr[ok] / d[ok])))); scales[s] = sc; e = sc * d[ok] - dr[ok]
            sg = np.load(SEG / f"{s}.npz")["label"][yi[ok], xi[ok]]
            for k, ids in CLASSES.items():
                cls[k].append(e[np.isin(sg, ids)])
            E.append(e); Dd.append(dr[ok])
            r = pixel_to_ray(xs, ys, W, H, conv, p.tilt); pts[s] = (p.center + r * (sc * D[ys, xs])[:, None], D * sc)
        e = np.concatenate(E); dd = np.concatenate(Dd); ls = np.log(list(scales.values()))
        # pairs
        pd_, pw = [], []
        for a in sweeps:
            for b in sweeps:
                pa, pb = by[a], by[b]
                if a == b or pa.floor_seq != pb.floor_seq or np.linalg.norm(pa.center - pb.center) > 4:
                    continue
                X = pts[a][0]; v = X - pb.center; dv = np.linalg.norm(v, axis=1)
                qx, qy = ray_to_pixel(v / dv[:, None], W, H, conv, pb.tilt)
                db = pts[b][1][np.clip(np.round(qy).astype(int), 0, H - 1), np.round(qx).astype(int) % W]
                diff = np.abs(dv - db); diff = diff[(dv < 8) & (diff < 0.5)]
                if len(diff) < 500:
                    continue
                pd_.append(np.median(diff)); pw.append((diff < 0.05).mean())
        out[model] = {"err_median_cm": round(100 * float(np.median(np.abs(e))), 2), "err_p90_cm": round(100 * float(np.percentile(np.abs(e), 90)), 1),
                      "within5_pct": round(100 * float((np.abs(e) < 0.05).mean()), 1),
                      **{f"{k}_cm": round(100 * float(np.median(np.abs(np.concatenate(v)))), 2) for k, v in cls.items()},
                      "far_4_8m_cm": round(100 * float(np.median(np.abs(e[(dd >= 4) & (dd < 8)]))), 1),
                      "scale_median": round(float(np.exp(np.median(ls))), 3), "scale_spread_pct": round(100 * float(np.std(ls)), 1),
                      "pairs": len(pd_), "pair_diff_median_cm": round(100 * float(np.median(pd_)), 2), "pair_within5_pct": round(100 * float(np.median(pw)), 1),
                      "view_overlap_disagreement_pct": None if all(o is None or np.isnan(o) for o in overs) else round(100 * float(np.nanmedian([o for o in overs if o is not None])), 2)}
        print(model, out[model], flush=True)
    f = DM / "eval.json"; old = json.loads(f.read_text()) if f.exists() else {}; old.update(out); f.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "index":
        index(sys.argv[2])
    else:
        run(*sys.argv[2:])
