"""Floor / ceiling v3: segmentation (OneFormer) + surface normals + height + connectivity. No Matterport
raycasts in the method; raycasts only score it.

Floor (any level): segment floor/outdoor ground AND normal up (or confident segment where normals are
                   unreliable), never stairs. Scale-free: includes outdoor and other-level floors.
Main floor       : floor-any connected to the floor under the camera AND height-consistent with a
                   tolerance that grows with distance; camera height re-estimated from nearby floor
                   pixels when Matterport's floor point disagrees by > 12 cm.
Ceiling          : segment ceiling AND normal down (or confident segment).

usage: python tools/floor_ceiling_v3.py data/T243_9Mjc534HGfP outputs/T243 runs/seg/T243 runs/A/raycast runs/A/analysis imgs/T243
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tools"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402
from floor_ceiling_v2 import classify as classify_v2, components, normals, peaks  # noqa: E402

ANG, CONF, MIN_PIX = 25.0, 0.75, 0.002
COLOURS = [(90, 90, 90), (60, 140, 230), (60, 200, 60), (230, 150, 40), (200, 60, 200), (230, 230, 0), (40, 90, 160), (255, 220, 150), (0, 160, 120)]


def classify_v3(p, D, valid, rays, seg, conf):
    h, w = D.shape; n = normals(D, rays); rz = rays[..., 2]
    lat = (0.5 - (np.arange(h)[:, None] + 0.5) / h) * 180 * np.ones((1, w))
    cz = np.cos(np.radians(ANG)); sure = conf > CONF
    floorlike = (seg == 2) | (seg == 8)
    any_floor = floorlike & (lat < -2) & (lat > P2.NADIR_DEG) & ((n[..., 2] > cz) | (sure & (lat < -10))) & (seg != 4)
    any_floor = components(any_floor, lambda m: m.mean() > MIN_PIX)
    # camera height: Matterport floor point, re-estimated from nearby floor pixels if they disagree
    hcam = p.center[2] - p.floor_point[2]
    near = any_floor & valid & (D < 2.5) & (rz < -0.3)
    hdata = float(np.median(D[near] * -rz[near])) if near.sum() > 500 else hcam
    reest = abs(hdata - hcam) > 0.12           # above depth noise (~5% of 1.47 m)
    hc = hdata if reest else hcam
    dplane = np.where(rz < -0.02, hc / np.maximum(-rz, 1e-6), np.inf)
    tol = np.clip(0.06 + 0.03 * np.maximum(dplane - 2, 0), 0.06, 0.20)
    consistent = valid & (np.abs(D / dplane - 1) < tol)
    seed = (lat > P2.NADIR_DEG) & (lat < P2.NADIR_DEG + 8)
    main = components(any_floor & consistent, lambda m: (m & seed).any() and m.mean() > MIN_PIX)
    ceil = (seg == 3) & (lat > 2) & ((n[..., 2] < -cz) | sure)
    ceil = components(ceil, lambda m: m.mean() > MIN_PIX)
    return dict(any_floor=any_floor, floor=main, ceil=ceil, hcam=hc, reestimated=bool(reest), lat=lat)


def main(cap_dir, out_root, seg_dir, rc_dir, ana_dir, img_dir):
    cap = load_capture(cap_dir); out_root = Path(out_root)
    conv = Convention(**json.loads((out_root / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((out_root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    tot = {k: np.zeros(3, int) for k in ("v2_floor", "floor", "v2_ceil", "ceil")}
    res, tiles = {}, []
    show = {20, 24, 29, 41, 44, 50, 54, 62}
    for f in sorted(Path(rc_dir).glob("*.npz"), key=lambda f: next(q.index for q in cap.panos if q.sweep_id == f.stem)):
        p = next(q for q in cap.panos if q.sweep_id == f.stem)
        s = np.load(Path(seg_dir) / f"{p.sweep_id}.npz"); seg = s["label"]; conf = s["conf"].astype(np.float32)
        D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], out_root / "phase2/depth")
        h, w = D.shape
        img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA)
        c3 = classify_v3(p, D, valid, rays, seg, conf); c2 = classify_v2(p, D, valid, rays, img)
        # evaluation only
        hits = np.load(f)["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1); r = v / dr[:, None]
        x, y = ray_to_pixel(r, w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
        inside = c3["lat"][yi, xi] > P2.NADIR_DEG
        # truth floor height from the raycasts alone: most common height of hits steeply below the camera
        steep = r[:, 2] < -0.6
        hz_ = np.round((hits[steep, 2] - p.center[2]) / 0.01) * 0.01
        vals, cnt = np.unique(hz_, return_counts=True)
        fz = p.center[2] + float(vals[cnt.argmax()]) if len(vals) else p.floor_point[2]
        t_floor = np.abs(hits[:, 2] - fz) < 0.03
        up = r[:, 2] > 0.1
        lv = peaks(hits[up, 2] - fz, 1.5, 6.0, min_frac=0.08)
        t_ceil = up & np.any([np.abs(hits[:, 2] - fz - L) < 0.03 for L in lv], axis=0) if lv else np.zeros(len(hits), bool)
        row = {"room": p.room, "camera_height_reestimated": c3["reestimated"], "camera_height_m": round(c3["hcam"], 3), "camera_height_raycast_m": round(p.center[2] - fz, 3), "camera_height_matterport_m": round(p.center[2] - p.floor_point[2], 3)}
        for k, pred, t in (("v2_floor", c2["floor"], t_floor), ("floor", c3["floor"], t_floor), ("v2_ceil", c2["ceil"], t_ceil), ("ceil", c3["ceil"], t_ceil)):
            pr = pred[yi, xi] & inside
            tp, fp, fn = int((pr & t).sum()), int((pr & ~t).sum()), int((~pr & t & inside).sum())
            tot[k] += (tp, fp, fn)
            row[k] = {"P": round(100 * tp / max(tp + fp, 1), 1), "R": round(100 * tp / max(tp + fn, 1), 1)}
        row["other_level_floor_pct_of_image"] = round(100 * float((c3["any_floor"] & ~c3["floor"]).mean()), 1)
        res[f"#{p.index}"] = row
        print(f"#{p.index:2d} {p.room:19s} floor v2 {row['v2_floor']} v3 {row['floor']} | ceil v2 {row['v2_ceil']} v3 {row['ceil']}"
              f" | cam h ours {row['camera_height_m']} mp {row['camera_height_matterport_m']} raycast {row['camera_height_raycast_m']}{' (re-estimated)' if c3['reestimated'] else ''}", flush=True)
        if p.index in show:
            sc = img.copy()
            for k, col in enumerate(COLOURS): sc[seg == k] = col
            segv = cv2.addWeighted(img, 0.35, sc, 0.65, 0)
            fin = img.copy(); fin[c3["any_floor"] & ~c3["floor"]] = (0, 160, 120); fin[c3["floor"]] = (60, 200, 60); fin[c3["ceil"]] = (230, 150, 40)
            fin = cv2.addWeighted(img, 0.4, fin, 0.6, 0)
            def lab(im, t):
                im = np.ascontiguousarray(cv2.resize(im, (960, 480))); cv2.rectangle(im, (0, 0), (960, 28), (0, 0, 0), -1)
                cv2.putText(im, t, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1); return im
            tiles.append(np.hstack([lab(segv, f"#{p.index} {p.room}: segmentation"),
                                    lab(fin, f"combined: main floor P/R {row['floor']['P']:.0f}/{row['floor']['R']:.0f}, ceiling {row['ceil']['P']:.0f}/{row['ceil']['R']:.0f}")]))
    res["_total"] = {k: {"P": round(100 * v[0] / max(v[0] + v[1], 1), 1), "R": round(100 * v[0] / max(v[0] + v[2], 1), 1)} for k, v in tot.items()}
    print("TOTAL", res["_total"])
    (Path(ana_dir) / "floor_ceiling_v3.json").write_text(json.dumps(res, indent=1))
    legend = np.full((40, 1920, 3), 255, np.uint8); x0 = 8
    for name, col in zip(["other", "wall", "floor", "ceiling", "stairs", "window", "door", "sky", "outdoor ground"], COLOURS):
        cv2.rectangle(legend, (x0, 10), (x0 + 20, 30), col, -1); cv2.putText(legend, name, (x0 + 26, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1); x0 += 150
    cv2.putText(legend, "| combined: green main floor, teal other-level floor, orange ceiling", (x0, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    for i in range(0, len(tiles), 4):
        cv2.imwrite(str(Path(img_dir) / f"10_segmentation_{i // 4 + 1}.jpg"), np.vstack([legend] + tiles[i:i + 4]), [cv2.IMWRITE_JPEG_QUALITY, 82])


if __name__ == "__main__":
    main(*sys.argv[1:7])
