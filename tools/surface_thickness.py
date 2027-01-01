"""How thick is one surface in the fused points, and why? For sampled surface spots: raw points (all panos, every 3rd
pixel) within R_TAN of the spot in its tangent plane; offset along the normal. Spread within one pano (noise) vs
offset between panos (each pano's surface at a different depth = mismatch).
usage: python tools/surface_thickness.py data/T243_9Mjc534HGfP outputs/T243_D runs/seg/T243_v2"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from panopc.data import load_capture
from panopc.floor import normals
from panopc.sphere import Convention
import p2_dense as P2
R_TAN, STRIDE = 0.10, 3
cap = load_capture(sys.argv[1]); run = Path(sys.argv[2]); p2 = run / "phase2"
conv = Convention(**json.loads((run / "phase1/calibration.json").read_text())["calibrated"]["convention"])
scj = json.loads((p2 / "depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
panos = [p for p in cap.panos if p.sweep_id in scj["params"]]
P, N, S, K, Dd = [], [], [], [], []
for c, p in enumerate(panos):
    D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth")
    n = normals(D, rays); seg = np.load(Path(sys.argv[3]) / f"{p.sweep_id}.npz")["label"]
    s = (slice(None, None, STRIDE), slice(None, None, STRIDE)); m = valid[s]
    P.append(p.center + D[s][m][:, None] * rays[s][m]); N.append(n[s][m]); S.append(np.full(int(m.sum()), c, np.int16)); K.append(seg[s][m]); Dd.append(D[s][m])
P, N, S, K, Dd = map(np.concatenate, (P, N, S, K, Dd))
tree = cKDTree(P); rng = np.random.default_rng(0); res = {c: [] for c in (1, 2, 3)}
for c in (1, 2, 3):
    for i in rng.choice(np.where(K == c)[0], 3000, replace=False):
        nb = np.array(tree.query_ball_point(P[i], R_TAN * 1.5)); n = N[i]
        off = (P[nb] - P[i]) @ n; tan = np.linalg.norm((P[nb] - P[i]) - off[:, None] * n, axis=1)
        nb, off = nb[(tan < R_TAN) & (np.abs(off) < 0.4) & (np.abs(N[nb] @ n) > 0.8)], off[(tan < R_TAN) & (np.abs(off) < 0.4) & (np.abs(N[nb] @ n) > 0.8)]
        sp = S[nb]; us = np.unique(sp)
        if len(us) < 2:
            continue
        med = np.array([np.median(off[sp == u]) for u in us]); within = np.median([np.percentile(off[sp == u], 90) - np.percentile(off[sp == u], 10) for u in us if (sp == u).sum() >= 5] or [np.nan])
        dist = np.median(Dd[nb]); res[c].append((med.max() - med.min(), np.std(med), within, len(us), dist, np.percentile(off, 90) - np.percentile(off, 10)))
for c, nm in ((1, "wall"), (2, "floor"), (3, "ceiling")):
    r = np.array(res[c]); far = r[:, 4] > 3
    print(f"{nm:8s} spots {len(r)}, panos per spot {np.median(r[:, 3]):.0f} | total thickness p10-p90 {100*np.median(r[:, 5]):.1f} cm | "
          f"within one pano {100*np.nanmedian(r[:, 2]):.1f} cm | between panos: std {100*np.median(r[:, 1]):.1f} cm, max-min {100*np.median(r[:, 0]):.1f} cm"
          f" (near <3 m {100*np.median(r[~far, 1]):.1f}, far {100*np.median(r[far, 1]):.1f})")
