"""Points rejected by the neighbour check in a run (evaluation only: errors from raycasts).

Per raycast pano: neighbour-check status per pixel (kept / rejected / unchecked, as p2_dense), then
  accuracy   error vs raycast of kept and rejected pixels (good < 5 cm, bad > 10 cm)
  contiguity connected components of rejected pixels (after a 5 px closing); share of rejected pixels in
             components >= 0.5 % / 2 % of the pano
  where      rejected share and error by surface class and by plane source (planes override of the run)
  rescue     what accepting rejected pixels on a plane would add (good / bad)
Pictures: status maps of 4 panos with the large rejected components outlined.

usage: python tools/rejected_analysis.py data/T243_9Mjc534HGfP outputs/T243_Cg runs/A/raycast runs/seg/T243 runs/C/metrics/rejected.json imgs/T243/C/26_rejected.jpg
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tools"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402
from wall_planes_test import neighbour_kept  # noqa: E402

CLS = {"floor": (2, 8), "wall": (1,), "ceiling": (3,), "other": (0, 4, 5, 6, 7)}
SRC = {0: "no plane", 1: "floor plane", 2: "wall planes", 3: "wall planes", 4: "wall planes", 5: "wall planes", 6: "wall planes", 7: "glass pane"}


def main(cap_dir, root, rc_dir, seg_dir, out_json, out_img):
    cap = load_capture(cap_dir); root = Path(root)
    conv = Convention(**json.loads((root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    panos = [p for p in cap.panos if p.sweep_id in scj["params"]]
    Ds, Vs, Rs = [], [], []
    for p in panos:
        D, v, r, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], root / "phase2/depth")
        Ds.append(D); Vs.append(v); Rs.append(r)
    rc = {f.stem: f for f in Path(rc_dir).glob("*.npz")}
    E = {"status": [], "err": [], "cls": [], "src": [], "comp_frac": []}
    comp_tot = {"rejected_px": 0, "in_ge_0.5pct": 0, "in_ge_2pct": 0}
    tiles = []
    for i, p in enumerate(panos):
        if p.sweep_id not in rc:
            continue
        st = neighbour_kept(i, panos, Ds, Vs, Rs, conv)                 # 0 invalid, 1 kept, 2 rejected, 3 unchecked
        h, w = st.shape
        rej = cv2.morphologyEx((st == 2).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        lab, n = label(rej); sizes = np.bincount(lab.ravel()); frac = sizes / (h * w); frac[0] = 0
        cfrac = frac[lab]
        r2 = st == 2
        comp_tot["rejected_px"] += int(r2.sum()); comp_tot["in_ge_0.5pct"] += int((r2 & (cfrac >= 0.005)).sum()); comp_tot["in_ge_2pct"] += int((r2 & (cfrac >= 0.02)).sum())
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        pf = root / "phase2/planes" / f"{p.sweep_id}.npz"
        src = np.load(pf)["source"] if pf.exists() else np.zeros((h, w), np.uint8)
        hits = np.load(rc[p.sweep_id])["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
        x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        ok = (st[yi, xi] > 0) & (dr > 0.3) & (dr < 8)
        E["status"].append(st[yi, xi][ok]); E["err"].append(np.abs(Ds[i][yi, xi] - dr)[ok]); E["cls"].append(seg[yi, xi][ok])
        E["src"].append(src[yi, xi][ok]); E["comp_frac"].append(cfrac[yi, xi][ok])
        if p.index in (26, 10, 49, 19):
            img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA); c = (img * 0.45).astype(np.uint8)
            for s_, col in ((1, (0, 170, 0)), (2, (0, 0, 230)), (3, (0, 200, 230))):
                c[st == s_] = (0.5 * c[st == s_] + 0.5 * np.array(col)).astype(np.uint8)
            big = (frac[lab] >= 0.005).astype(np.uint8)
            cnt, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(c, cnt, -1, (255, 255, 255), 2)
            c = cv2.resize(c, (960, 480)); cv2.rectangle(c, (0, 0), (960, 22), (0, 0, 0), -1)
            cv2.putText(c, f"#{p.index} {p.room}: green kept, red rejected, yellow unchecked; white = rejected blobs >= 0.5 % of pano", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            tiles.append(c)
        print(f"#{p.index} done", flush=True)
    S = {k: np.concatenate(v) for k, v in E.items()}
    def stats(m):
        e = S["err"][m]
        return {"n": int(m.sum()), "median_cm": round(100 * float(np.median(e)), 1), "p90_cm": round(100 * float(np.percentile(e, 90)), 1),
                "good_lt5cm_pct": round(100 * float((e < 0.05).mean()), 1), "bad_gt10cm_pct": round(100 * float((e > 0.10).mean()), 1)} if m.any() else None
    out = {"share_pct": {nm: round(100 * float((S["status"] == k).mean()), 1) for k, nm in ((1, "kept"), (2, "rejected"), (3, "unchecked"))},
           "accuracy": {nm: stats(S["status"] == k) for k, nm in ((1, "kept"), (2, "rejected"), (3, "unchecked"))},
           "contiguity": {"rejected_in_blobs_ge_0.5pct_of_pano": round(100 * comp_tot["in_ge_0.5pct"] / max(comp_tot["rejected_px"], 1), 1),
                          "rejected_in_blobs_ge_2pct_of_pano": round(100 * comp_tot["in_ge_2pct"] / max(comp_tot["rejected_px"], 1), 1),
                          "rejected_in_big_blobs_accuracy": stats((S["status"] == 2) & (S["comp_frac"] >= 0.02)),
                          "rejected_in_small_blobs_accuracy": stats((S["status"] == 2) & (S["comp_frac"] < 0.005))},
           "by_class": {}, "by_plane_source": {}}
    for nm, ids in CLS.items():
        m = np.isin(S["cls"], ids)
        out["by_class"][nm] = {"rejected_pct": round(100 * float((S["status"][m] == 2).mean()), 1), "rejected": stats(m & (S["status"] == 2)), "kept": stats(m & (S["status"] == 1))}
    for nm in sorted(set(SRC.values())):
        ks = [k for k, v in SRC.items() if v == nm]; m = np.isin(S["src"], ks)
        if m.any():
            out["by_plane_source"][nm] = {"rejected_pct": round(100 * float((S["status"][m] == 2).mean()), 1), "rejected": stats(m & (S["status"] == 2)), "kept": stats(m & (S["status"] == 1))}
    on_plane = np.isin(S["src"], [1, 2, 3, 4, 5, 6])
    out["rescue_rejected_on_planes"] = {"rejected_pixels_rescued_pct": round(100 * float((on_plane & (S["status"] == 2)).sum()) / max(int((S["status"] == 2).sum()), 1), 1),
                                       "rescued": stats(on_plane & (S["status"] == 2))}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True); Path(out_json).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    Path(out_img).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_img, np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles) - 1, 2)]), [cv2.IMWRITE_JPEG_QUALITY, 82])


if __name__ == "__main__":
    main(*sys.argv[1:7])
