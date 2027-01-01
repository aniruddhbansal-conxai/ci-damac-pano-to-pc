"""Disagreement colours of the fused mesh (tools/surface_disagreement.py) seen from panos: the webpage copy's vertex colours
drawn into the pano with its surface depth (visible vertices only), next to the pano image.
usage: python tools/surface_disagreement_views.py data/T243_9Mjc534HGfP outputs/T243_E viewer/data/T243/mesh_E_surface_disagree.ply imgs/T243/E/surface 50 26 34 3"""
import sys
from pathlib import Path
import cv2, numpy as np, open3d as o3d
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from panopc.sphere import ray_to_pixel
from p3_surface import load
cap, conv, scj, rows, panos, p2 = load(sys.argv[1], sys.argv[2]); m = o3d.io.read_triangle_mesh(sys.argv[3])
V = np.asarray(m.vertices); C = (np.asarray(m.vertex_colors) * 255).astype(np.uint8)[:, ::-1]; out = Path(sys.argv[4])
for p in [q for q in panos if q.index in [int(a) for a in sys.argv[5:]]]:
    S = np.load(Path(sys.argv[2]) / "surface/depth" / f"{p.sweep_id}.npz")["depth"]; h, w = S.shape
    v = V - p.center; d = np.linalg.norm(v, axis=1); x, y = ray_to_pixel(v / d[:, None], w, h, conv, p.tilt)
    xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1); vis = np.abs(S[yi, xi] - d) < 0.05
    o = np.argsort(-d[vis]); im = np.zeros((h, w, 3), np.uint8); im[yi[vis][o], xi[vis][o]] = C[vis][o]
    im = cv2.dilate(im, np.ones((5, 5), np.uint8))
    img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA); ov = np.where(im.any(2, keepdims=True), (0.35 * img + 0.65 * im).astype(np.uint8), img // 3)
    cv2.putText(ov, f"#{p.index}: views vs fused mesh: green <3 cm, yellow 3-10, red >10, blue one pano, grey none", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(str(out / f"disagree_{p.index}.jpg"), cv2.resize(np.vstack([img, ov]), (w // 2, h)), [cv2.IMWRITE_JPEG_QUALITY, 85])
