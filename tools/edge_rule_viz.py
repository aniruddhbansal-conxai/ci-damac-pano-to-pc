"""Where are the pixels the edge rule removed (run D) that run E keeps, and how good are they? Evaluation only:
error vs Matterport raycasts. Top: pano. Bottom: grey = valid in both runs, coloured = new in E (green |e| < 5 cm,
yellow 5-30 cm, red > 30 cm), black = invalid in both.
usage: python tools/edge_rule_viz.py data/T243_9Mjc534HGfP runs/A/raycast outputs/T243_D outputs/T243_E imgs/T243/E 50 26"""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from panopc.data import load_capture
from panopc.sphere import Convention, ray_to_pixel
import p2_dense as P2
cap = load_capture(sys.argv[1]); rc = {f.stem: f for f in Path(sys.argv[2]).glob("*.npz")}; dR, eR = Path(sys.argv[3]), Path(sys.argv[4]); out = Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
conv = Convention(**json.loads((dR / "phase1/calibration.json").read_text())["calibrated"]["convention"])
def md(root, p):
    scj = json.loads((root / "phase2/depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    return P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], root / "phase2/depth")
want = [int(a) for a in sys.argv[6:]]
for p in [q for q in cap.panos if q.sweep_id in rc and (not want or q.index in want)]:
    DD, vD, _, _ = md(dR, p); DE, vE, _, _ = md(eR, p); h, w = DE.shape
    hits = np.load(rc[p.sweep_id])["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
    x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
    err = np.full((h, w), np.nan, np.float32); err[yi, xi] = DE[yi, xi] - dr
    err = cv2.dilate(np.nan_to_num(np.abs(err), nan=-1), np.ones((3, 3), np.uint8))   # fill gaps between hits (max |e| nearby)
    vis = np.zeros((h, w, 3), np.uint8); vis[vD & vE] = (110, 110, 110); new = vE & ~vD
    col = np.where((err < 0)[..., None], (255, 255, 255), np.where((err < 0.05)[..., None], (0, 200, 0), np.where((err < 0.30)[..., None], (0, 220, 255), (0, 0, 255))))
    vis[new] = col[new]
    img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA)
    lab = f"#{p.index}: new pixels in E {100 * new.mean():.1f} % of the pano; green <5 cm, yellow 5-30, red >30 cm, white = no raycast hit"
    cv2.putText(vis, lab, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(str(out / f"edge_rule_{p.index}.jpg"), np.vstack([img, vis]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(p.index, "done")
