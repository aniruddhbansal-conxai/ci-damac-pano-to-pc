"""Why does the visibility test fail? For sampled voxels x cameras within MAX_D: compare the camera's own depth at the
voxel's pixel with the voxel distance. diff = D_cam - d.
 seen |diff| < tol; near miss tol..30 cm (same surface, depth disagrees = inconsistency); occluded diff < -30 cm;
 beyond diff > +30 cm (the camera sees through where the voxel is: the voxel floats in its view).
usage: python tools/views_visfail.py data/T243_9Mjc534HGfP outputs/T243_D outputs/T243_D/views/diag/state.npz"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from panopc.data import load_capture
from panopc.sphere import Convention, ray_to_pixel
import p2_dense as P2
cap = load_capture(sys.argv[1]); run = Path(sys.argv[2]); p2 = run / "phase2"; z = np.load(sys.argv[3])
conv = Convention(**json.loads((run / "phase1/calibration.json").read_text())["calibrated"]["convention"])
scj = json.loads((p2 / "depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
panos = [p for p in cap.panos if p.sweep_id in scj["params"]]
VX, VN, VK = z["VX"], z["VN"], z["VK"]; s = np.random.default_rng(1).choice(len(VX), 100000, replace=False)
X, N, K = VX[s], VN[s], VK[s]; cats = np.zeros((len(s), 5), int)   # seen, near, occluded, beyond, invalid
for p in panos:
    D, valid, _, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth")
    v = X - p.center; d = np.linalg.norm(v, axis=1); u = v / d[:, None]
    cand = (d > 0.3) & (d < 8.0) & (np.abs((N * u).sum(1)) > 0.2)     # facing the camera
    h, w = D.shape; x, y = ray_to_pixel(u, w, h, conv, p.tilt)
    xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
    df = D[yi, xi] - d; tol = np.maximum(0.05, 0.05 * d); ok = valid[yi, xi]
    c = np.select([~ok, np.abs(df) < tol, np.abs(df) < 0.30, df < 0], [4, 0, 1, 2], 3)
    for k in range(5):
        cats[:, k] += cand & (c == k)
names = ["other", "wall", "floor", "ceiling"]
lab = ["seen", "near miss (5-30 cm off)", "occluded", "beyond (voxel floats)", "invalid pixel"]
for cl in [None, 1, 2, 3, 0]:
    m = np.ones(len(s), bool) if cl is None else K == cl; t = cats[m].sum(0)
    print(f"{'all' if cl is None else names[cl]:8s} per voxel: {np.median(cats[m].sum(1)):.0f} facing cameras within 8 m | " + ", ".join(f"{l} {100*t[k]/t.sum():.0f}%" for k, l in enumerate(lab)))
near_seen = cats[:, 1] / np.maximum(cats[:, 0] + cats[:, 1], 1)
print(f"near misses as share of (seen + near): median {100*np.median(near_seen):.0f} %; if near misses counted as seen, median cameras seeing a voxel {np.median(cats[:,0]):.0f} -> {np.median(cats[:,0]+cats[:,1]):.0f}")
