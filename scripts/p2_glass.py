"""Window glass: mask the view through glass per pano, and set aside the anchors seen through it.

Mask per pano (1920x960), from the segmentation and MoGe's relative depth (no scale needed: only depth
ratios inside one pano are used):
  openings  window components (label 5), and door components (label 6) that show sky / outdoor ground /
            window inside them (glass sliding doors; open doorways between rooms are not masked)
  per opening: the component with holes filled, plus the pixels inside its outline (convex hull) that lie
            beyond the surrounding wall (depth > BEYOND x median depth of the wall ring around it), plus
            sky / outdoor ground inside the outline. Known gap: lower panes of tall glass doors that the
            segmentation misses and MoGe sees as near (growing into connected far regions was tried: it spills
            into ceilings / walls around the opening)
  sky       everywhere (no surface)
Observations inside a mask are dropped from sparse.npz (an anchor stays for the panos that see it directly;
it is dropped when fewer than 2 panos keep it); the through-glass observations and their anchors go to
sparse_glass.npz (kept for later use, e.g. aligning captures); sparse.npz before is sparse_preglass.npz.
p2_dense.metric_depth treats masked pixels as invalid when phase2/glass/<sweep>.npz exists, so the view
through glass enters neither the scale fit, the planes, nor the cloud and mesh.

Beyond the window plane: for each opening, a vertical plane is fitted to the 3D points of the wall ring
around it (metric depth of <scale_root>); anchors (triangulated 3D) and depth pixels inside the opening's
sector (its columns + margin, rows down by its height) that lie more than OUT_M outside that plane are
added: this catches the view through lower panes the segmentation misses; the room around the window is
inside the plane, so it is not caught.

usage: python scripts/p2_glass.py data/T243_9Mjc534HGfP outputs/T243_Cg runs/seg/T243_v2 outputs/T243_Cv2/mask2_c0.5
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, label

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from panopc.data import load_capture  # noqa: E402

W0, H0 = 4096, 2048
BEYOND, MIN_PX, RING, OUT_M = 1.10, 400, 15, 0.15
WINDOW, DOOR, SKY, OUTDOOR, WALL = 5, 6, 7, 8, 1


def glass_mask(seg, dist, valid):
    h, w = seg.shape; out = seg == SKY; opens = []
    for cls in (WINDOW, DOOR):
        lab, n = label(seg == cls)
        for i in range(1, n + 1):
            c = lab == i
            if c.sum() < MIN_PX:
                continue
            f = binary_fill_holes(c)
            cnt, _ = cv2.findContours(f.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = np.zeros((h, w), np.uint8); cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cnt))], 1); hull = hull.astype(bool)
            outside = hull & np.isin(seg, (SKY, OUTDOOR, WINDOW))
            if cls == DOOR and outside.sum() < 0.02 * hull.sum():
                continue                                               # an ordinary door / doorway
            ring = cv2.dilate(hull.astype(np.uint8), np.ones((RING, RING), np.uint8)).astype(bool) & ~hull & valid
            wall = ring & (seg == WALL)
            ref = wall if wall.sum() >= 50 else ring
            m = f.copy() if cls == WINDOW else np.zeros_like(f)
            if ref.sum() >= 50:
                beyond = dist > BEYOND * float(np.median(dist[ref]))
                m |= hull & beyond
            m |= outside
            out |= m; opens.append(hull)
    return cv2.dilate(out.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool), opens


def window_plane(hull, seg, D, valid, rays):
    """Vertical plane (camera-relative n, o: n.X = o, n pointing outwards) of the wall ring around an opening."""
    ring = cv2.dilate(hull.astype(np.uint8), np.ones((RING, RING), np.uint8)).astype(bool) & ~hull & valid & (seg == WALL)
    if ring.sum() < 50:
        return None
    X = D[ring][:, None] * rays[ring]; c = X.mean(0)
    _, _, vt = np.linalg.svd(X - c, full_matrices=False); n = vt[2]
    if abs(n[2]) > 0.3:
        return None                                                    # not a vertical wall
    n = np.array([n[0], n[1], 0.0]); n /= np.linalg.norm(n); n = n if n @ c > 0 else -n
    return n, float(np.median(X @ n))


def sector(hull):
    """Search box of an opening: its columns (+ a margin), rows from just above it down by its height."""
    h, w = hull.shape; ys, xs = np.where(hull); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    mx, hh = max(10, (x1 - x0) // 10), y1 - y0
    box = np.zeros((h, w), bool); box[max(0, y0 - hh // 10):min(h, y1 + hh), max(0, x0 - mx):min(w, x1 + mx + 1)] = True
    return box


def main(cap_dir, out_root, seg_dir, scale_root):
    import p2_dense as P2
    from panopc.sphere import Convention
    cap = load_capture(cap_dir); p2 = Path(out_root) / "phase2"; od = p2 / "glass"; od.mkdir(exist_ok=True)
    conv = Convention(**json.loads((Path(out_root) / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((Path(scale_root) / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    sp_path = p2 / "sparse.npz"; pre = p2 / "sparse_preglass.npz"
    if not pre.exists():
        shutil.copy(sp_path, pre)
    sp = dict(np.load(pre))
    op, ox, opt = sp["obs_pano"], sp["obs_xy"], sp["obs_point"]
    inmask = np.zeros(len(op), bool); per = []
    for j, p in enumerate(cap.panos):
        z = np.load(p2 / "depth" / f"{p.sweep_id}.npz"); dist, valid = z["dist"].astype(np.float32), z["mask"].astype(bool)
        seg = np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"]
        h, w = seg.shape
        m, opens = glass_mask(seg, cv2.resize(dist, (w, h)), cv2.resize(valid.astype(np.uint8), (w, h)).astype(bool))
        s = np.where(op == j)[0]
        axy = np.clip((ox[s, 0] * w / W0).astype(int), 0, w - 1), np.clip((ox[s, 1] * h / H0).astype(int), 0, h - 1)
        hit = m[axy[1], axy[0]]; n_seg = int(hit.sum()); added_px = 0
        # beyond the window plane: anchors (triangulated 3D) and depth pixels in the opening's sector that lie
        # more than OUT_M outside the plane of the wall around the window
        if opens and p.sweep_id in scj["params"]:
            D, dval, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], Path(scale_root) / "phase2/depth", planes=False)
            A = sp["xyz"][opt[s]].astype(float) - p.center
            for hull in opens:
                pl = window_plane(hull, seg, D, dval, rays)
                if pl is None:
                    continue
                nrm, off = pl; box = sector(hull)
                hit |= box[axy[1], axy[0]] & (A @ nrm > off + OUT_M)
                px = box & dval & ((D[..., None] * rays) @ nrm > off + OUT_M) & ~m
                m |= px; added_px += int(px.sum())
        inmask[s] = hit
        olab = np.zeros((h, w), np.int16)
        for k, hull in enumerate(opens):
            olab[hull & (olab == 0)] = k + 1
        np.savez_compressed(od / f"{p.sweep_id}.npz", mask=m, openings=olab)
        per.append({"pano": p.index, "room": p.room, "mask_pct": round(100 * float(m.mean()), 2), "obs_in_mask": int(hit.sum()),
                    "obs_by_segmentation": n_seg, "obs_added_by_plane": int(hit.sum()) - n_seg, "pixels_added_by_plane": added_px})
    # drop only the observations seen through glass (per pano); an anchor stays for the panos that see it
    # directly, and is set aside only when fewer than 2 panos keep an observation of it
    keep_obs = ~inmask
    n_pan = np.zeros(len(sp["xyz"]), int)
    pairs = np.unique(np.stack([opt[keep_obs], op[keep_obs]], 1), axis=0); np.add.at(n_pan, pairs[:, 0], 1)
    keep_pt = n_pan >= 2
    def subset(sel_pt, sel_obs):
        remap = -np.ones(len(sel_pt), int); remap[np.where(sel_pt)[0]] = np.arange(sel_pt.sum())
        o = sel_obs & sel_pt[opt]; d = {k: v for k, v in sp.items()}
        for k in ("xyz", "rgb", "n_obs", "n_panos", "err_px", "parallax_deg"):
            d[k] = sp[k][sel_pt]
        for k in ("obs_pano", "obs_kp", "obs_xy", "obs_err_px"):
            d[k] = sp[k][o]
        d["obs_point"] = remap[opt[o]]
        return d
    np.savez_compressed(sp_path, **subset(keep_pt, keep_obs))
    glass_pt = np.zeros(len(sp["xyz"]), bool); np.logical_or.at(glass_pt, opt, inmask)
    np.savez_compressed(p2 / "sparse_glass.npz", **subset(glass_pt, inmask))
    keep = keep_pt
    summ = {"anchors_in": int(len(keep)), "anchors_with_a_glass_observation": int(glass_pt.sum()), "anchors_kept": int(keep.sum()),
            "observations_in": int(len(op)), "observations_through_glass": int(inmask.sum()),
            "by_segmentation_obs": int(sum(r["obs_by_segmentation"] for r in per)), "added_by_plane_obs": int(sum(r["obs_added_by_plane"] for r in per)),
            "mask_pct_median": float(np.median([r["mask_pct"] for r in per])), "params": {"beyond": BEYOND, "min_px": MIN_PX, "ring": RING, "out_m": OUT_M}}
    (p2 / "glass.json").write_text(json.dumps({"summary": summ, "panos": per}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
