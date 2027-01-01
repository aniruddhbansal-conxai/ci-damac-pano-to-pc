"""Consistent surface: one mesh fused from all panos, drawn back into every pano as its depth.

Every pano then uses the same geometry: a surface point has one position, and the depth of every pano that sees it
agrees by construction (pixel -> own ray -> mesh; mesh point -> projection -> pixel). Pipeline-only inputs: depth of a
run (metric_depth) and the neighbour-check masks of its dense step (p2_dense.py masks/<sweep>.npz).

1. candidates   voxels (VOX) within +-TRUNC of the surface along every used pixel's ray, plus the 6 neighbours of the
                surface voxel (no lateral gaps at far range); used = kept or unchecked by the neighbour check (rejected
                pixels left out: a neighbour contradicts them)
2. fusion       one volume for all panos (no per-storey meshes). Per pano every candidate voxel is projected into the
                pano (projective TSDF): sdf = depth at the pixel - voxel distance, truncated to +-TRUNC, voxels more
                than TRUNC behind the surface untouched; free space in front (sdf > TRUNC) counts as +1, so a view
                that sees through a stray surface removes it. Weight per pixel = max(cos incidence, W_MIN_COS) /
                max(distance, 0.5 m): head-on, close views count most
3. mesh         marching cubes (Open3D VoxelBlockGrid) where the summed weight >= MIN_WEIGHT; components under
                MIN_TRIANGLES removed; vertex colour = weighted image colour
4. surface depth  the mesh drawn into every pano with a z-buffer (triangles projected to the equirect, barycentric
                depth, nearest per pixel); depth/<sweep>.npz: depth (0 = no mesh), and the pano's own depth for
                comparison; summary.json: coverage and agreement with the pano's own depth

usage: python scripts/p3_surface.py data/T243_9Mjc534HGfP outputs/T243_E imgs/T243/E/surface
"""

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import open3d.core as o3c
import torch
from torch.utils.dlpack import to_dlpack

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from panopc.data import load_capture  # noqa: E402
from panopc.raster import Proj, draw  # noqa: E402
from panopc.sphere import Convention  # noqa: E402
import p2_dense as P2  # noqa: E402

VOX, TRUNC, MAX_D = 0.02, 0.10, 8.0
W_MIN_COS, MIN_WEIGHT, MIN_TRIANGLES = 0.05, 0.05, 200
BLOCK_R, CHUNK = 16, 20_000_000
SHIFT = 1 << 20
dev = torch.device("cuda")


def pack(k):
    return ((k[:, 0] + SHIFT) << 42) | ((k[:, 1] + SHIFT) << 21) | (k[:, 2] + SHIFT)


def unpack(c):
    return torch.stack([(c >> 42) - SHIFT, ((c >> 21) & (2 * SHIFT - 1)) - SHIFT, (c & (2 * SHIFT - 1)) - SHIFT], 1)


def load(cap_dir, run):
    cap = load_capture(cap_dir); run = Path(run); p2 = run / "phase2"
    conv = Convention(**json.loads((run / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((p2 / "depth_scale.json").read_text()); rows = {r["index"]: r for r in scj["panos"]}
    panos = [p for p in cap.panos if p.sweep_id in scj["params"]]
    return cap, conv, scj, rows, panos, p2


def main(cap_dir, run, img_dir):
    t0 = time.time(); cap, conv, scj, rows, panos, p2 = load(cap_dir, run)
    od = Path(run) / "surface"; (od / "depth").mkdir(parents=True, exist_ok=True); img_dir = Path(img_dir); img_dir.mkdir(parents=True, exist_ok=True)
    data = []
    for p in panos:
        D, valid, rays, _ = P2.metric_depth(p, conv, rows[p.index], scj["params"][p.sweep_id], p2 / "depth")
        mk = np.load(p2 / "dense/masks" / f"{p.sweep_id}.npz"); use = (mk["keep"] | mk["unverified"]) & valid
        wpx = np.maximum(P2.incidence_cos(D, rays), W_MIN_COS) / np.maximum(D, 0.5)
        h, w = D.shape; img = cv2.resize(cv2.imread(str(p.image)), (w, h), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32)
        data.append(dict(p=p, D=D, valid=valid, use=use, rays=rays, wpx=wpx.astype(np.float32), img=img))
    h, w = data[0]["D"].shape
    print(f"depth loaded ({len(panos)} panos, {h}x{w}): {time.time() - t0:.0f}s", flush=True)

    # ---- 1. candidate voxels
    offs = torch.arange(-TRUNC, TRUNC + 1e-6, VOX / 2, device=dev)
    nb6 = torch.tensor([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], device=dev)
    keys = torch.zeros(0, dtype=torch.int64, device=dev)
    for d in data:
        c = torch.tensor(d["p"].center, dtype=torch.float32, device=dev)
        r = torch.tensor(d["rays"][d["use"]], dtype=torch.float32, device=dev); D = torch.tensor(d["D"][d["use"]], device=dev)
        new = []
        for i in range(0, len(D), 500_000):
            rr, dd = r[i:i + 500_000], D[i:i + 500_000]
            band = c + (dd[:, None, None] + offs[None, :, None]) * rr[:, None, :]
            new.append(torch.unique(pack(torch.round(band.reshape(-1, 3) / VOX).long())))
            surf = torch.round((c + dd[:, None] * rr) / VOX).long()
            new.append(torch.unique(pack((surf[:, None, :] + nb6[None]).reshape(-1, 3))))
        keys = torch.unique(torch.cat([keys, *new]))
    M = len(keys); print(f"candidates: {M / 1e6:.1f} M voxels, {time.time() - t0:.0f}s", flush=True)

    # ---- 2. projective fusion
    tsum = torch.zeros(M, device=dev); wsum = torch.zeros(M, device=dev); csum = torch.zeros(M, 3, device=dev)
    for d in data:
        c = torch.tensor(d["p"].center, dtype=torch.float32, device=dev); pr = Proj(conv, d["p"].tilt, w, h, dev)
        Dt = torch.tensor(np.where(d["use"], d["D"], 0), device=dev); Wt = torch.tensor(d["wpx"], device=dev); It = torch.tensor(d["img"], device=dev)
        for i in range(0, M, CHUNK):
            X = unpack(keys[i:i + CHUNK]).float() * VOX; v = X - c; dist = torch.linalg.norm(v, dim=1)
            m = (dist > 0.3) & (dist < MAX_D); idx = torch.nonzero(m)[:, 0]
            if len(idx) == 0:
                continue
            x, y = pr(v[idx]); xi = torch.remainder(torch.round(x).long(), w); yi = torch.round(y).long().clamp(0, h - 1)
            Dp = Dt[yi, xi]; sdf = Dp - dist[idx]
            upd = (Dp > 0) & (sdf > -TRUNC); j = idx[upd] + i
            t = (sdf[upd] / TRUNC).clamp(max=1.0); ww = Wt[yi[upd], xi[upd]]
            tsum.index_add_(0, j, ww * t); wsum.index_add_(0, j, ww); csum.index_add_(0, j, ww[:, None] * It[yi[upd], xi[upd]])
    print(f"fusion done: {time.time() - t0:.0f}s", flush=True)

    # ---- 3. mesh (Open3D marching cubes on the fused voxels)
    if os.environ.get("P3S_DUMP"):                                      # diagnostics: the fused volume
        np.savez(os.environ["P3S_DUMP"], keys=keys.cpu().numpy(), t=(tsum / wsum.clamp_min(1e-9)).cpu().numpy(), w=wsum.cpu().numpy())
    ok = wsum >= MIN_WEIGHT * 0.5                                        # neighbours of extracted cells must exist
    kk = unpack(keys[ok]).int(); tv = (tsum[ok] / wsum[ok])[:, None]; wv = wsum[ok][:, None]; cv = (csum[ok] / wsum[ok][:, None])
    del tsum, csum
    blk = torch.div(kk, BLOCK_R, rounding_mode="floor"); ub = unpack(torch.unique(pack(blk.long()))).int()
    od3 = o3c.Device(os.environ.get("P3S_O3D_DEVICE", "CUDA:0"))
    vbg = o3d.t.geometry.VoxelBlockGrid(attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
                                        attr_channels=((1), (1), (3)), voxel_size=VOX, block_resolution=BLOCK_R, block_count=int(len(ub) * 1.1) + 16, device=od3)
    hm = vbg.hashmap(); T = lambda x: o3c.Tensor.from_dlpack(to_dlpack(x.contiguous())).to(od3)
    hm.activate(T(ub)); buf, found = hm.find(T(blk))
    buf = torch.from_dlpack(buf.to_dlpack()).long().to(dev); found = torch.from_dlpack(found.to(o3c.uint8).to_dlpack()).bool().to(dev); loc = kk - blk * BLOCK_R
    print(f"voxel blocks: {len(ub)}, voxels {len(kk) / 1e6:.1f} M, block found for {100 * found.float().mean():.2f} % of voxels, hashmap size {hm.size()}", flush=True)
    flat = buf * BLOCK_R ** 3 + loc[:, 2] * BLOCK_R * BLOCK_R + loc[:, 1] * BLOCK_R + loc[:, 0]
    vbg.attribute("tsdf").reshape((-1, 1))[T(flat)] = T(tv)
    vbg.attribute("weight").reshape((-1, 1))[T(flat)] = T(wv)
    vbg.attribute("color").reshape((-1, 3))[T(flat)] = T(cv)
    mesh = vbg.extract_triangle_mesh(weight_threshold=MIN_WEIGHT).to_legacy()
    del vbg, hm
    n_raw = len(mesh.triangles); nv0 = len(mesh.vertices)
    mesh.merge_close_vertices(VOX * 0.01)                               # vertices on block borders come out duplicated
    print(f"vertices merged across voxel-block borders: {nv0} -> {len(mesh.vertices)}", flush=True)
    tc, nt, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(nt)[np.asarray(tc)] < MIN_TRIANGLES); mesh.remove_unreferenced_vertices(); mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(od / "mesh.ply"), mesh)
    print(f"mesh: {n_raw} -> {len(mesh.triangles)} triangles after removing small pieces, {time.time() - t0:.0f}s", flush=True)

    # ---- 4. surface depth per pano (z-buffer)
    V = torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32, device=dev); F = torch.tensor(np.asarray(mesh.triangles), dtype=torch.long, device=dev)
    per, dropped = [], 0
    for d in data:
        p = d["p"]; S, nd = draw(V, F, p.center, conv, p.tilt, w, h, MAX_D); dropped += nd   # panopc/raster.py
        np.savez_compressed(od / "depth" / f"{p.sweep_id}.npz", depth=S)
        cov = S > 0; vv = d["valid"]; diff = np.abs(S - d["D"])[cov & vv]
        per.append({"index": p.index, "room": p.room, "covered_pct_of_valid": round(100 * float((cov & vv).sum() / max(vv.sum(), 1)), 1),
                    "covered_pct_of_pano": round(100 * float(cov.mean()), 1),
                    "own_vs_surface_median_cm": round(100 * float(np.median(diff)), 2), "own_vs_surface_within5_pct": round(100 * float((diff < 0.05).mean()), 1),
                    "surface_in_front_by_10cm_pct": round(100 * float(((d["D"] - S) > 0.10)[cov & vv].mean()), 1)})
        if p.index in (50, 10, 26):
            col = lambda Z: np.where((Z > 0)[..., None], cv2.applyColorMap((255 * np.clip((np.log(np.clip(Z, 0.5, 10)) - np.log(0.5)) / np.log(20), 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO), 0)
            dif = np.clip((S - d["D"]) / 0.10 * 127 + 128, 0, 255).astype(np.uint8); dif = cv2.applyColorMap(dif, cv2.COLORMAP_JET); dif[~(cov & vv)] = 0
            ims = [d["img"][..., ::-1].astype(np.uint8), col(np.where(vv, d["D"], 0)), col(S), dif]
            labs = ["pano", "own depth (valid pixels)", "surface depth (mesh drawn into the pano)", "surface - own (blue -10 cm, red +10 cm)"]
            for im_, lb in zip(ims, labs):
                cv2.putText(im_, f"#{p.index} {lb}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.imwrite(str(img_dir / f"surface_{p.index}.jpg"), cv2.resize(np.vstack(ims), (w // 2, 2 * h)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    summ = {"mesh_triangles": len(mesh.triangles), "mesh_triangles_before_cleanup": n_raw, "candidate_voxels_M": round(M / 1e6, 1),
            "triangles_too_large_to_draw": dropped,
            **{k: float(np.median([r[k] for r in per])) for k in ("covered_pct_of_valid", "covered_pct_of_pano", "own_vs_surface_median_cm", "own_vs_surface_within5_pct", "surface_in_front_by_10cm_pct")},
            "params": {"vox": VOX, "trunc": TRUNC, "max_d": MAX_D, "w_min_cos": W_MIN_COS, "min_weight": MIN_WEIGHT}, "per_pano": per, "seconds": round(time.time() - t0)}
    (od / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "per_pano"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
