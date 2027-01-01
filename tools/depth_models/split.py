"""Depth-model test, step 1 (pano-pc env): every pano -> the 12 perspective views MoGe-2 uses (icosahedron vertices,
90 deg FOV), with their cameras both in MoGe's pano frame (for its merge) and in our world frame (for pose-conditioned
multi-view models across panos).

World frame: MoGe's pano frame is tied to the image by its own sphere mapping, ours by panopc.sphere (convention + tilt).
For every pano the rotation MoGe pano frame -> world is fitted on all pixels (Kabsch). The fit is not exact: our calibrated
convention has a latitude offset (lat0, -0.78 deg on T243) that no rotation expresses. So the world-frame views are sampled
again with our own mapping (world ray -> ray_to_pixel), exact for the world cameras w2c / K.

Writes outputs/depth_models/views/<sweep>.npz:
  views    uint8 (12, R, R, 3)    RGB
  extr     float32 (12, 4, 4)     MoGe w2c (pano frame), as panopc.depth / merge_panorama_depth use it
  intr     float32 (12, 3, 3)     normalised intrinsics (MoGe / utils3d)
  w2c      float32 (12, 4, 4)     OpenCV w2c in our world frame (metres; camera at the pano centre)
  K        float32 (12, 3, 3)     intrinsics in pixels of the R x R view (OpenCV: pixel i has its centre at i)
  views_w  uint8 (12, R, R, 3)    RGB sampled for the world cameras (w2c, K) with panopc.sphere
usage: python tools/depth_models/split.py data/T243_9Mjc534HGfP outputs/T243 [res 504] [fov 90] [n 0] [sweeps file]
  fov / n: instead of MoGe's 12 views at 90 deg, n views (Fibonacci sphere) of fov degrees -> outputs/depth_models/views_f<fov>n<n>
  (for models that are not told the field of view: their geometry bends towards the edges of wide views)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "third_party/MoGe"))
from moge.utils.panorama import get_panorama_cameras, spherical_uv_to_directions, split_panorama_image  # noqa: E402
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, pixel_to_ray, ray_to_pixel  # noqa: E402


def moge_to_world(conv, tilt, W=480, H=240):
    """Rotation R with world_dir = R @ moge_dir for the same image pixel."""
    x, y = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0); x, y = x.ravel(), y.ravel()
    dm = spherical_uv_to_directions(np.stack([(x + 0.5) / W, (y + 0.5) / H], -1))
    dw = pixel_to_ray(x, y, W, H, conv, tilt)
    U, _, Vt = np.linalg.svd(dw.T @ dm); R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    res = np.degrees(np.arccos(np.clip((dm @ R.T * dw).sum(1), -1, 1)))
    return R, float(np.percentile(res, 99))


def cameras(fov, n):
    """n look-at cameras on a Fibonacci sphere (none exactly at a pole), fov degrees, MoGe / utils3d conventions."""
    import utils3d
    k = np.arange(n) + 0.5; z = 1 - 2 * k / n; r = np.sqrt(1 - z ** 2); a = np.pi * (3 - np.sqrt(5)) * k
    dirs = np.stack([r * np.cos(a), r * np.sin(a), z], 1)
    intr = utils3d.np.intrinsics_from_fov(fov_x=np.deg2rad(fov), fov_y=np.deg2rad(fov))
    return utils3d.np.extrinsics_look_at([0, 0, 0], dirs, [0, 0, 1]).astype(np.float32), [intr] * n


def main(cap_dir, run, res=504, fov=90, n=0, only=None):
    res, fov, n = int(res), float(fov), int(n); cap = load_capture(cap_dir)
    out = ROOT / "outputs/depth_models" / (f"views_f{fov:g}n{n}" if n else "views"); out.mkdir(parents=True, exist_ok=True)
    keep = set(Path(only).read_text().split()) if only else None
    conv = Convention(**json.loads((ROOT / run / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    extr, intr = cameras(fov, n) if n else get_panorama_cameras(); extr = np.array(extr, np.float32); intr = np.array(intr, np.float32)
    K = intr.copy(); K[:, :2] *= res
    worst = 0
    for p in cap.panos:
        if keep is not None and p.sweep_id not in keep:
            continue
        R, r99 = moge_to_world(conv, p.tilt); worst = max(worst, r99)
        rgb = cv2.cvtColor(cv2.imread(str(p.image)), cv2.COLOR_BGR2RGB)
        views = np.stack(split_panorama_image(rgb, extr, intr, res))
        w2c = np.zeros_like(extr); c = np.asarray(p.center, float)
        for i, e in enumerate(extr):                          # e: MoGe pano frame -> camera; camera -> world = R @ e[:3,:3].T
            Rcw = e[:3, :3] @ R.T                                 # world -> camera rotation
            w2c[i, :3, :3] = Rcw; w2c[i, :3, 3] = -Rcw @ c; w2c[i, 3, 3] = 1
        u, v = np.meshgrid(np.arange(res) + 0.5, np.arange(res) + 0.5); vw = []
        for i in range(len(extr)):
            rc = np.stack([(u - K[i, 0, 2]) / K[i, 0, 0], (v - K[i, 1, 2]) / K[i, 1, 1], np.ones_like(u)], -1)
            d = rc.reshape(-1, 3) @ w2c[i, :3, :3]                                 # camera ray -> world ray (R^T r)
            x, y = ray_to_pixel(d, rgb.shape[1], rgb.shape[0], conv, p.tilt)
            vw.append(cv2.remap(rgb, x.reshape(res, res).astype(np.float32), y.reshape(res, res).astype(np.float32),
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP))
        Kcv = K.copy(); Kcv[:, :2, 2] -= 0.5                                         # OpenCV: pixel i has centre i
        np.savez(out / f"{p.sweep_id}.npz", views=views, extr=extr, intr=intr, w2c=w2c, K=Kcv, views_w=np.stack(vw))
    print(f"{len(cap.panos)} panos -> {out}; frame fit residual p99 (worst pano) {worst:.3f} deg")


if __name__ == "__main__":
    main(*sys.argv[1:7])
