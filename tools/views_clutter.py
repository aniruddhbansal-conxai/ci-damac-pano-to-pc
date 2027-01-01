"""Why is a camera's owned area cluttered? For one pano: face pixels -> voxel (as p3_views) -> owner camera; picture
coloured by owner; for 'clutter' pixels (owner differs from the 15x15 majority around it) test why the majority
camera lost: not visible (depth off / invalid pixel / beyond MAX_D) or visible but lost on score.
usage: python tools/views_clutter.py data/T243_9Mjc534HGfP outputs/T243_D outputs/T243_D/views/diag/state_dist.npz 50 out.jpg"""
import json, os, sys
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from panopc.data import load_capture
from panopc.sphere import Convention, pixel_to_ray, ray_to_pixel, render_view, view_rays
import p2_dense as P2
from p3_views import FACES, NB26, VOX, encode
cap = load_capture(sys.argv[1]); run = Path(sys.argv[2]); p2 = run / "phase2"; z = np.load(sys.argv[3]); target = int(sys.argv[4])
conv = Convention(**json.loads((run / "phase1/calibration.json").read_text())["calibrated"]["convention"])
scj = json.loads((p2 / "depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
panos = [p for p in cap.panos if p.sweep_id in scj["params"]]; t = [p.index for p in panos].index(target)
VX, vk, lab, topP = z["VX"], z["vkeys"], z["lab"], z["topP"]; nv = len(VX)
lo = (VX - (vk + 1) * VOX).max(0); hi = (VX - vk * VOX).min(0); origin = (lo + hi) / 2
dims = vk.max(0) + 2; code = encode(vk, dims); o = np.argsort(code); cs = code[o]
def lookup(k):
    c = encode(k, dims); i = np.clip(np.searchsorted(cs, c), 0, nv - 1); return np.where(cs[i] == c, o[i], -1)
DV = {c: P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth")[:2] for c, p in enumerate(panos)}
if os.environ.get("P3_DEPTH") == "surface":                            # same depth as the assignment used
    for c, p in enumerate(panos):
        S = np.load(run / "surface/depth" / f"{p.sweep_id}.npz")["depth"]; DV[c] = (S, (S > 0.2) & (S < 8.0))
p = panos[t]; D, V = DV[t]; h, w = D.shape; eq = cv2.imread(str(p.image)); pal = np.random.default_rng(3).integers(40, 230, (len(panos), 3)).astype(np.uint8)
tiles = []; reasons = {"majority cam not in top-6 (not visible)": 0, "visible, lost on score/smoothing": 0}; why = {"depth off": [], "invalid pixel": 0, "beyond 8 m / behind": 0}
own_nvox = []
for fi, (yaw, pitch) in enumerate(FACES.values()):
    img, _, _ = render_view(eq, view_rays(yaw, pitch, 90.0, 256))
    _, ex, ey = render_view(np.zeros((h, w), np.uint8), view_rays(yaw, pitch, 90.0, 256))   # coordinates in the depth map's size
    xi, yi = np.round(ex).astype(int) % w, np.clip(np.round(ey).astype(int), 0, h - 1)
    r = pixel_to_ray(ex.ravel(), ey.ravel(), w, h, conv, p.tilt)
    X = p.center + D[yi, xi].reshape(-1, 1) * r; kx = np.floor((X - origin) / VOX).astype(np.int64); vi = lookup(kx)
    for off in NB26:
        m = vi < 0
        if not m.any(): break
        vi[m] = lookup(kx[m] + off)
    vi = vi.reshape(256, 256); ok = (vi >= 0) & V[yi, xi] & (lab[np.maximum(vi, 0)] >= 0)
    own = np.where(ok, lab[np.maximum(vi, 0)], -1)
    # majority owner in a 15x15 window
    maj = np.full_like(own, -1); best = np.zeros(own.shape)
    for c in np.unique(own[own >= 0]):
        f = ndimage.uniform_filter((own == c).astype(float), 15)
        maj = np.where(f > best, c, maj); best = np.maximum(f, best)
    clutter = ok & (own != maj) & (maj >= 0)
    for yy, xx in zip(*np.where(clutter)):
        v = vi[yy, xx]; m = maj[yy, xx]
        if (topP[v] == m).any():
            reasons["visible, lost on score/smoothing"] += 1; continue
        reasons["majority cam not in top-6 (not visible)"] += 1
        pm = panos[m]; dv = VX[v] - pm.center; d = np.linalg.norm(dv); Dm, Vm = DV[m]
        x, y = ray_to_pixel((dv / d)[None], w, h, conv, pm.tilt); xm, ym = int(round(x[0])) % w, int(np.clip(round(y[0]), 0, h - 1))
        if d >= 8 or d < 0.3: why["beyond 8 m / behind"] += 1
        elif not Vm[ym, xm]: why["invalid pixel"] += 1
        else: why["depth off"].append(Dm[ym, xm] - d)
    col = np.where(own[..., None] >= 0, pal[np.maximum(own, 0)], 0).astype(np.uint8)
    ov = (0.45 * img + 0.55 * col).astype(np.uint8); ov[clutter] = (255, 255, 255); ov[own == t] = (0.45 * img[own == t] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)   # this camera: magenta
    ov = cv2.resize(ov, (360, 360), interpolation=cv2.INTER_NEAREST)
    cv2.putText(ov, f"#{target} {list(FACES)[fi]}: clutter {100 * clutter.sum() / max(ok.sum(), 1):.0f}%", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    tiles.append(ov)
cv2.imwrite(sys.argv[5], np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]), [cv2.IMWRITE_JPEG_QUALITY, 88])
n = sum(reasons.values()); print("clutter pixels:", n); [print(f"  {k}: {100 * v / n:.0f} %") for k, v in reasons.items()]
dd = np.array(why["depth off"]); nn = reasons["majority cam not in top-6 (not visible)"]
print(f"  of the not-visible: depth off {100 * len(dd) / nn:.0f} % (its depth minus voxel distance: median {100*np.median(dd):.1f} cm, |.| median {100*np.median(np.abs(dd)):.1f} cm, "
      f"within 30 cm {100*(np.abs(dd) < 0.3).mean():.0f} %), invalid pixel {100 * why['invalid pixel'] / nn:.0f} %, beyond/behind {100 * why['beyond 8 m / behind'] / nn:.0f} %")
