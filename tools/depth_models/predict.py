"""Depth-model test, step 2 (depthany env): candidate depth models on the views of tools/depth_models/split.py.

models:
  da2         DA^2 (haodongli/DA-2, Apache 2.0): whole equirect in, distance per pixel out (no views)
  da3mono     DA3Mono-Large (Apache 2.0) on MoGe's 12 views of each pano, one view at a time
  da3metric   DA3Metric-Large (Apache 2.0), same; its metric factor (focal / 300) is per view and cancels in the merge
  da3pano     DA3-LARGE-1.1 (CC BY-NC 4.0) on the 12 views of a pano jointly, their relative poses given
  da3multi    DA3-LARGE-1.1 on the 12 views of the pano + those of its NEIGHBOURS nearest panos (same storey), all with
              world poses (metric, from stage 1) -> depth in the scale of the poses (metres); da3multi<k>: k neighbours;
              _c: metric scale = spread of the given pano centres / spread of the predicted ones, for every pano (DA3's own
              RANSAC pose alignment failed silently on #61 Garage: depth 5e4 x too small)

Writes outputs/depth_models/<model>/raw/<sweep>.npz:
  da2:       dist float32 (960, 1920)
  others:    dist float32 (12, R, R)  distance along each view pixel's ray; frame = 'moge' (views / extr / intr) or
             'world' (views_w / w2c / K)
usage: python tools/depth_models/predict.py <model> <sweep ids file or 'all'> [data/T243_9Mjc534HGfP]
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
VIEWS = ROOT / "outputs/depth_models/views"


def views_dir(kind):
    """<model>_f<fov>n<n>: the narrower view set of split.py (fov, n); else MoGe's 12 views."""
    tag = next((t for t in kind.split("_")[1:] if t.startswith("f") and "n" in t), None)
    return VIEWS.parent / f"views_{tag}" if tag else VIEWS
NEIGHBOURS = 2


def ray_norm(K, res):
    u, v = np.meshgrid(np.arange(res), np.arange(res))
    return np.sqrt(((u - K[0, 2]) / K[0, 0]) ** 2 + ((v - K[1, 2]) / K[1, 1]) ** 2 + 1)


def run_da2(sweeps, images):
    sys.path.insert(0, str(ROOT / "third_party/DA-2/src"))
    from da2.model.spherevit import SphereViT
    cfg = json.loads((ROOT / "third_party/DA-2/configs/infer.json").read_text())
    model = SphereViT.from_pretrained("haodongli/DA-2", config=cfg).to("cuda").eval()      # .to() sets the device its sphere grid uses
    cfg["spherevit"]["dtype"] = next(model.parameters()).dtype
    for s in sweeps:
        t = time.time(); rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(images[s])), (1920, 960), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb.transpose(2, 0, 1) / 255.0).cuda().to(cfg["spherevit"]["dtype"])[None]
        with torch.no_grad(), torch.autocast("cuda"):
            d = model(x)
        yield s, {"dist": d.float().squeeze().cpu().numpy()}, time.time() - t


def run_da3(kind, sweeps, centres, floors):
    sys.path.insert(0, str(ROOT / "third_party/Depth-Anything-3/src"))
    from depth_anything_3.api import DepthAnything3
    single = kind.startswith(("da3mono", "da3metric"))                # one view at a time, MoGe's views and merge
    mid = ("depth-anything/DA3MONO-LARGE" if kind.startswith("da3mono") else "depth-anything/DA3METRIC-LARGE" if kind.startswith("da3metric")
           else "depth-anything/DA3-LARGE-1.1")
    vdir = views_dir(kind)
    model = DepthAnything3.from_pretrained(mid).cuda().eval()
    for s in sweeps:
        t = time.time(); z = np.load(vdir / f"{s}.npz"); res = z["views"].shape[1]
        if single:
            K = z["intr"][0].copy(); K[:2] *= res; K[:2, 2] -= 0.5          # MoGe views: normalised intrinsics
            depth = []
            for v in z["views"]:
                depth.append(model.inference([v], process_res=res).depth[0])
            depth = np.stack(depth); frame = "moge"; align = "none"
        else:
            ids = [s]
            base, _, opt = kind.partition("_"); by_centres = opt == "c"   # da3multi<k>[_c]: k neighbours (2); _c = scale by centres
            if kind.startswith("da3multi"):
                nb = int(base[8:] or NEIGHBOURS)
                others = [o for o in centres if o != s and floors[o] == floors[s]]
                ids += sorted(others, key=lambda o: np.linalg.norm(centres[o] - centres[s]))[:nb]
            zz = [np.load(vdir / f"{o}.npz") for o in ids]
            imgs = [v for q in zz for v in q["views_w"]]
            ext = np.concatenate([q["w2c"] for q in zz]).astype(np.float32); ixt = np.concatenate([q["K"] for q in zz]).astype(np.float32)
            if kind == "da3pano":                                         # one centre: no baseline, poses relative to the pano
                ext = ext.copy(); ext[:, :3, 3] = 0
            if kind == "da3pano":       # final pose alignment (Umeyama) is degenerate without baseline; it only rescales -> skip
                model._align_to_input_extrinsics_intrinsics = lambda ex, ix, pred, *a, **k: pred
            align = "da3"
            try:
                if by_centres:
                    raise RuntimeError("Umeyama skipped: scale by centres")
                pr = model.inference(imgs, extrinsics=ext, intrinsics=ixt, align_to_input_ext_scale=kind.startswith("da3multi"), process_res=res)
            except Exception as e:     # DA3's RANSAC Umeyama can pick inliers of one centre only (error), or fail silently (#61)
                if not kind.startswith("da3multi") or "Umeyama" not in str(e):
                    raise
                orig = model._align_to_input_extrinsics_intrinsics
                model._align_to_input_extrinsics_intrinsics = lambda ex, ix, pred, *a, **k: pred
                try:
                    pr = model.inference(imgs, extrinsics=ext, intrinsics=ixt, process_res=res)
                finally:
                    model._align_to_input_extrinsics_intrinsics = orig
                # scale = spread of the given pano centres / spread of the predicted ones (3 distinct centres: never degenerate)
                pe = np.asarray(pr.extrinsics); cp = -np.einsum("nji,nj->ni", pe[:, :3, :3], pe[:, :3, 3])
                ci = -np.einsum("nji,nj->ni", ext[:, :3, :3], ext[:, :3, 3]); g = np.repeat(np.arange(len(ids)), len(zz[0]["views_w"]))
                mp = np.stack([cp[g == k].mean(0) for k in range(len(ids))]); mi = np.stack([ci[g == k].mean(0) for k in range(len(ids))])
                sc = np.sqrt(((mi - mi.mean(0)) ** 2).sum() / ((mp - mp.mean(0)) ** 2).sum()); pr.depth = pr.depth * sc
                align = f"centres (scale {sc:.4f})"
            nv = len(z["views_w"]); depth = pr.depth[:nv]; K = z["K"][0]; frame = "world"
            if pr.depth.shape[1] != res:
                raise RuntimeError(f"depth {pr.depth.shape} != view size {res}")
        yield s, {"dist": (depth * ray_norm(K, res)[None]).astype(np.float32), "frame": frame, "align": align if not single else "none"}, time.time() - t


def main(kind, which, cap_dir="data/T243_9Mjc534HGfP"):
    out = ROOT / "outputs/depth_models" / kind / "raw"; out.mkdir(parents=True, exist_ok=True)
    cap = json.loads((ROOT / "outputs/depth_models/panos.json").read_text())       # written by eval.py: sweep -> image, centre, floor
    sweeps = list(cap) if which == "all" else Path(which).read_text().split()
    todo = [s for s in sweeps if not (out / f"{s}.npz").exists()]
    if kind == "da2":
        gen = run_da2(todo, {s: cap[s]["image"] for s in cap})
    else:
        gen = run_da3(kind, todo, {s: np.array(cap[s]["c"]) for s in cap}, {s: cap[s]["floor"] for s in cap})
    for s, arrs, dt in gen:
        np.savez(out / f"{s}.npz", **arrs); print(f"{kind} {s}: {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
