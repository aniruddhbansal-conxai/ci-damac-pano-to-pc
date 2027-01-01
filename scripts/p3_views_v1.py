"""Optimal view v1 = v0 (p3_views.py: voxel ownership, superpixel clean-up, 360 deg masks) + resolution per region, a
coverage check, an audit of v0's masks, and angle crops. v0's ownership is not changed.

Pipeline-only inputs: the run's fused mesh (p3_surface.py), v0's voxels / regions / 360 deg masks, glass masks, pane
planes, segmentation, poses. Visibility: panopc/meshvis.py (who sees which mesh triangle).

1. GSD         resolution on the surface in mm per pano pixel: distance x (2 pi / PANO_W) / cos(incidence). Per v0
               region (its 5 cm voxels, owner camera): median, worst 10 % (p90) and at the centre; cameras that see the
               region at <= GOOD_GSD_X x the owner's GSD on at least half of it; the best other one is the backup
2. coverage    every mesh triangle once, by area: covered (inside the own mask of a camera that sees it), margin only,
               seen but lost (a camera sees it, no mask has it), blind (no camera sees it), party wall (blind, outer face
               of the long side walls next to the neighbouring villas: no view needed), artefact (mesh piece under
               MIN_PIECE_M2); also the area owned by more than one camera
3. audit       per camera, the own pixels of its v0 mask: tripod (below the nadir limit, the tripod hides the floor),
               through glass (view through window glass, or a window pixel whose surface is not the window), nearer
               camera (v0's own rule broken: a camera at <= NEARER_X x the owner's distance sees that surface within
               GATE_DEG incidence, e.g. the louvre / frame patches), finer view (information: another camera sees it at
               <= FINER_X x the GSD), no surface (no mesh behind the pixel); area on the surface in m2
4. crops       panopc/crops.py on each own + margin mask: exact yaw / pitch / FOV per crop, all own pixels covered

outputs: <run>/views_v1/ regions_gsd.csv, crops.csv, per_camera.csv, coverage.json, tri_status.npz, summary.json;
pictures <img_dir>/equirect/<idx>.jpg (own bright, margin yellow, through glass red, better view orange, no surface
purple, crops green)
usage: python scripts/p3_views_v1.py data/T243_9Mjc534HGfP outputs/T243_G outputs/T243_G/views_surface_reg \
           imgs/T243/G/views_surface_reg/equirect/masks runs/seg/T243_v2 imgs/T243/G/views_v1
"""
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panopc import meshvis  # noqa: E402
from panopc.crops import choose_crops, crop_frame  # noqa: E402
from panopc.data import load_capture  # noqa: E402
from panopc.raster import BIG_BBOX, draw  # noqa: E402
from panopc.sphere import Convention, pixel_lonlat, ray_to_pixel  # noqa: E402

GOOD_GSD_X, FINER_X, NEARER_X, GATE_DEG, MIN_PIECE_M2, PARTY_M, PARTY_COS = 2.0, 0.5, 0.8, 70.0, 0.25, 0.5, 0.9
MIN_FLAG_M2 = 0.05                     # audit flags: connected areas smaller than this are speckle of the visibility test
CROP_W = 1024
STATUS = ["covered", "margin_only", "seen_lost", "blind", "party_wall", "artefact"]
CLS_NAMES = ["other", "wall", "floor", "ceiling", "stairs", "window", "door", "sky", "outdoor"]
dev = torch.device("cuda")


def wq(vals, w, q):
    o = np.argsort(vals); cw = np.cumsum(w[o])
    return float(vals[o][min(np.searchsorted(cw, q * cw[-1]), len(o) - 1)])


def main(cap_dir, run, v0_dir, mask_dir, seg_dir, img_dir):
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    cap = load_capture(cap_dir); run, v0_dir, mask_dir = Path(run), Path(v0_dir), Path(mask_dir); p2 = run / "phase2"
    od = run / "views_v1"; od.mkdir(parents=True, exist_ok=True); img_dir = Path(img_dir); (img_dir / "equirect").mkdir(parents=True, exist_ok=True)
    conv = Convention(**json.loads((run / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    panos = list(cap.panos); npn = len(panos); centers = np.stack([p.center for p in panos])
    PANO_W = cv2.imread(str(panos[0].image)).shape[1]; ALPHA = 2 * np.pi / PANO_W
    old = run / "regions_v1" / "mesh_dec.ply"                          # reuse a decimated mesh made for this run
    if old.exists() and not (od / "mesh_dec.ply").exists():
        shutil.copy2(old, od / "mesh_dec.ply")
    M = meshvis.load_mesh(run, od); F, area, cen, nrm, E = M["F"], M["area"], M["cen"], M["nrm"], M["E"]; nf = len(F)
    log(f"mesh: {nf} triangles, {area.sum():.0f} m2")
    pc, pt, cls, Vt, Ft = meshvis.visibility(M, panos, conv, p2, seg_dir, dev, log)
    v = cen[pt] - centers[pc]; pd_ = np.linalg.norm(v, axis=1); pcos = np.abs((v / pd_[:, None] * nrm[pt]).sum(1))
    pg = 1000 * pd_ * ALPHA / np.maximum(pcos, 0.05)                   # GSD of every (camera, triangle) view, mm / px
    bestg = np.full(nf, np.inf); np.minimum.at(bestg, pt, pg); seen = np.isfinite(bestg)
    nearg = np.full(nf, np.inf); gt = pcos >= np.cos(np.radians(GATE_DEG)); np.minimum.at(nearg, pt[gt], pd_[gt])   # nearest camera within the gate

    # ---- 2. coverage: claims of v0's masks on the triangles their camera sees
    masks = {f.stem.split("_", 1)[1]: cv2.imread(str(f), 0) for f in mask_dir.glob("*.png")}
    mh, mw = next(iter(masks.values())).shape
    o = np.argsort(pc, kind="stable"); pcs, pts, pds = pc[o], pt[o], pd_[o]; bnd = np.searchsorted(pcs, np.arange(npn + 1))
    ncore = np.zeros(nf, np.int16); nmarg = np.zeros(nf, np.int16); own = np.full(nf, -1, np.int32); ownd = np.full(nf, np.inf)
    for ci, p in enumerate(panos):
        t = pts[bnd[ci]:bnd[ci + 1]]; d = pds[bnd[ci]:bnd[ci + 1]]; m = masks.get(p.sweep_id)
        if m is None or not len(t):
            continue
        u = cen[t] - p.center; x, y = ray_to_pixel(u / np.linalg.norm(u, axis=1)[:, None], mw, mh, conv, p.tilt)
        val = m[np.clip(np.round(y).astype(int), 0, mh - 1), np.round(x).astype(int) % mw]
        core = val == 255; ncore[t[core]] += 1; nmarg[t[val == 128]] += 1
        take = core & (d < ownd[t]); own[t[take]] = ci; ownd[t[take]] = d[take]
    comp = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(nf, nf)), directed=False)[1]
    artefact = np.bincount(comp, area)[comp] < MIN_PIECE_M2
    bj = json.loads((p2 / "bounds.json").read_text()); L = bj["limits_rotated_frame_m"]; a = np.radians(bj["axes_angle_deg"])
    uax = np.array([np.cos(a), np.sin(a), 0.0]); uu = cen @ uax
    party = ((np.abs(uu - L["umin"]) < PARTY_M) | (np.abs(uu - L["umax"]) < PARTY_M)) & (np.abs(nrm @ uax) > PARTY_COS)
    st = np.full(nf, 3, np.uint8)                                      # blind
    st[seen] = 2; st[nmarg > 0] = 1; st[ncore > 0] = 0
    st[(st == 3) & party] = 4; st[artefact] = 5
    A = area.sum(); cov = {s: round(100 * float(area[st == k].sum() / A), 2) for k, s in enumerate(STATUS)}
    cov_m2 = {s: round(float(area[st == k].sum()), 1) for k, s in enumerate(STATUS)}
    overlap = round(100 * float(area[ncore > 1].sum() / A), 2)
    _, near = cKDTree(centers).query(cen); storey = np.array([p.floor_seq for p in panos])[near]; room = np.array([p.room for p in panos])[near]
    per_storey = {int(s): {k: round(100 * float(area[(storey == s) & (st == j)].sum() / area[storey == s].sum()), 2) for j, k in enumerate(STATUS)} for s in np.unique(storey)}
    gaps = pd.DataFrame({"room": room, "area": area, "st": st})
    gap_rooms = gaps[gaps.st.isin((2, 3))].groupby(["room", "st"]).area.sum().unstack(fill_value=0).rename(columns={2: "seen_lost_m2", 3: "blind_m2"})
    gap_rooms = gap_rooms.reindex(columns=["seen_lost_m2", "blind_m2"], fill_value=0).round(2).sort_values("seen_lost_m2", ascending=False)
    owng = np.full(nf, np.nan, np.float32); ok_ = own[pt] == pc; owng[pt[ok_]] = pg[ok_]
    cv_ = st == 0
    log(f"coverage (% of {A:.0f} m2): {cov}; owned by > 1 camera {overlap} %")

    # ---- 1. GSD per v0 region (voxels)
    vz = np.load(v0_dir / "voxels.npz"); R = pd.read_csv(v0_dir / "regions.csv")
    vx, vn, vo, vr = vz["xyz"].astype(np.float64), vz["normal"].astype(np.float64), vz["owner"].astype(int), vz["region"].astype(int)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9); hv = vo >= 0
    def vgsd(idx, cam):
        u = vx[idx] - centers[cam]; d = np.linalg.norm(u, axis=1); c = np.abs((u / d[:, None] * vn[idx]).sum(1))
        return 1000 * d * ALPHA / np.maximum(c, 0.05)
    iv = np.flatnonzero(hv); g_own = vgsd(iv, vo[iv])
    dn, tn = cKDTree(cen).query(vx[iv], distance_upper_bound=0.05); hasn = np.isfinite(dn)
    o2 = np.argsort(pt, kind="stable"); ptt, pcc = pt[o2], pc[o2]; b2 = np.searchsorted(ptt, np.arange(nf + 1))
    tv = np.where(hasn, tn, 0); cnt = np.where(hasn, b2[np.minimum(tv + 1, nf)] - b2[tv], 0)
    rep = np.repeat(np.arange(len(iv)), cnt); idx = np.repeat(b2[tv], cnt) + np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    cams = pcc[idx]; gv = vgsd(iv[rep], cams); good = gv <= GOOD_GSD_X * g_own[rep]
    reg_of = vr[iv]; nvox_r = np.bincount(reg_of, minlength=len(R))
    k = reg_of[rep[good]].astype(np.int64) * npn + cams[good]; uk, ik = np.unique(k, return_inverse=True)
    kc = np.bincount(ik); kg = np.bincount(ik, gv[good]) / kc; kr, kcam = uk // npn, uk % npn
    frac = kc / np.maximum(nvox_r[kr], 1)
    ordr = np.argsort(reg_of, kind="stable"); rs = reg_of[ordr]; rb = np.searchsorted(rs, np.arange(len(R) + 1))
    rows = []
    for r in range(len(R)):
        sel = ordr[rb[r]:rb[r + 1]]
        if not len(sel):
            rows.append({}); continue
        g = g_own[sel]; ownc = vo[iv[sel[0]]]
        cen_r = R.loc[r, ["x", "y", "z"]].to_numpy(float); ci_ = sel[np.argmin(np.linalg.norm(vx[iv[sel]] - cen_r, axis=1))]
        m = (kr == r) & (frac >= 0.5); alt = m & (kcam != ownc)
        b = int(np.argmax(np.where(alt, frac, -1))) if alt.any() else -1
        rows.append({"gsd_median_mm": round(float(np.median(g)), 2), "gsd_p90_mm": round(float(np.percentile(g, 90)), 2),
                     "gsd_centre_mm": round(float(g_own[ci_]), 2), "cameras_within_2x_gsd": int(m.sum()),
                     "backup_gsd_pano": panos[kcam[b]].index if b >= 0 else -1, "backup_gsd_mm": round(float(kg[b]), 2) if b >= 0 else np.nan})
    RG = pd.concat([R, pd.DataFrame(rows)], axis=1); RG.to_csv(od / "regions_gsd.csv", index=False)
    main_r = RG[~RG.fragment]
    log(f"GSD: {len(main_r)} regions, p90 GSD median {main_r.gsd_p90_mm.median():.1f} mm/px (p90 over regions {main_r.gsd_p90_mm.quantile(0.9):.1f})")

    # ---- 3. audit and 4. crops, per camera
    W2, H2 = mw, mh; nadir = meshvis.nadir_mask(W2, H2)
    lonp, latp = pixel_lonlat(np.arange(W2)[None, :], np.arange(H2)[:, None], W2, H2); omega = (2 * np.pi / W2) ** 2 * np.cos(latp)
    crow, frows = [], []
    for ci, p in enumerate(panos):
        m = masks.get(p.sweep_id)
        if m is None:
            continue
        _, _, T = draw(Vt, Ft, p.center, conv, p.tilt, W2, H2, meshvis.MAX_D, ids=True, max_bbox=BIG_BBOX)
        block = meshvis.blocked(p, p2, W2, H2, nadir)
        seg = cv2.resize(np.load(Path(seg_dir) / f"{p.sweep_id}.npz")["label"], (W2, H2), interpolation=cv2.INTER_NEAREST)
        hit = T >= 0; Tc = np.maximum(T, 0); core = m == 255; marg = m == 128
        tripod = core & hit & nadir
        glass = core & hit & ~tripod & (block | ((seg == meshvis.WINDOW) & (cls[Tc] != meshvis.WINDOW)))
        valid = core & hit & ~glass & ~tripod; nosurf = core & ~hit
        u = cen[Tc] - p.center; d = np.linalg.norm(u, axis=-1); c = np.abs((u / np.maximum(d[..., None], 1e-9) * nrm[Tc]).sum(-1))
        g = 1000 * d * ALPHA / np.maximum(c, 0.05); better = valid & (bestg[Tc] < FINER_X * g); nearer = valid & (nearg[Tc] < NEARER_X * d)
        pa = d ** 2 * omega / np.maximum(c, 0.05)                      # surface area per pixel, m2
        for fl in (better, nearer, glass):                             # drop specks under MIN_FLAG_M2
            n_, lab_ = cv2.connectedComponents(fl.astype(np.uint8), connectivity=8)
            if n_ > 1:
                fl &= (np.bincount(lab_.ravel(), pa.ravel(), n_) >= MIN_FLAG_M2)[lab_]
        own_a = float(pa[core & hit].sum())
        small = cv2.resize(((core | marg) * 255).astype(np.uint8), (CROP_W, int(H2 * CROP_W / W2)), interpolation=cv2.INTER_NEAREST) > 0
        crops, unc = choose_crops(small, (PANO_W / CROP_W) ** 2)
        for j, cp in enumerate(crops):
            cp.pop("_pix"); crow.append({"pano": p.index, "room": p.room, "sweep": p.sweep_id, "crop": j, **cp})
        frows.append({"pano": p.index, "room": p.room, "own_pct_of_pano": round(100 * float(core.mean()), 2), "own_area_m2": round(own_a, 2),
                      "through_glass_m2": round(float(pa[glass].sum()), 2), "through_glass_pct": round(100 * float(pa[glass].sum()) / max(own_a, 1e-9), 2),
                      "tripod_m2": round(float(pa[tripod].sum()), 2),
                      "nearer_camera_m2": round(float(pa[nearer].sum()), 2), "nearer_camera_pct": round(100 * float(pa[nearer].sum()) / max(own_a, 1e-9), 2),
                      "finer_view_m2": round(float(pa[better].sum()), 2), "finer_view_pct": round(100 * float(pa[better].sum()) / max(own_a, 1e-9), 2),
                      "no_surface_pct_of_own_px": round(100 * float(nosurf.sum()) / max(int(core.sum()), 1), 2),
                      "gsd_median_mm": round(wq(g[valid], pa[valid], 0.5), 2) if valid.any() else np.nan,
                      "gsd_p90_mm": round(wq(g[valid], pa[valid], 0.9), 2) if valid.any() else np.nan,
                      "crops": len(crops), "own_px_outside_crops": unc})
        img = cv2.resize(cv2.imread(str(p.image)), (W2, H2), interpolation=cv2.INTER_AREA)
        vis = (img * 0.3).astype(np.uint8); vis[core] = img[core]
        for mk, col, al in ((marg, (0, 210, 255), 0.45), (nearer, (0, 140, 255), 0.6), (glass, (40, 40, 255), 0.6), (tripod, (255, 120, 0), 0.6), (nosurf, (200, 60, 160), 0.6)):
            vis[mk] = ((1 - al) * vis[mk] + al * np.array(col)).astype(np.uint8)
        for cp in crops:
            fw, rt, up = crop_frame(cp["yaw"], cp["pitch"]); tx, ty = np.tan(np.radians(cp["h_fov"]) / 2), np.tan(np.radians(cp["v_fov"]) / 2)
            s_ = np.linspace(-1, 1, 160); bd = np.concatenate([np.stack([s_, -np.ones_like(s_)], 1), np.stack([np.ones_like(s_), s_], 1),
                                                              np.stack([-s_, np.ones_like(s_)], 1), np.stack([-np.ones_like(s_), -s_], 1)])
            r_ = fw[None] + bd[:, :1] * tx * rt[None] + bd[:, 1:] * ty * up[None]; r_ /= np.linalg.norm(r_, axis=1, keepdims=True)
            lo_, la_ = np.arctan2(r_[:, 1], r_[:, 0]) % (2 * np.pi), np.arcsin(np.clip(r_[:, 2], -1, 1))
            xs_, ys_ = lo_ / (2 * np.pi) * W2 - 0.5, (0.5 - la_ / np.pi) * H2 - 0.5
            for q in range(len(xs_) - 1):
                if abs(xs_[q + 1] - xs_[q]) < W2 / 2:
                    cv2.line(vis, (int(xs_[q]), int(ys_[q])), (int(xs_[q + 1]), int(ys_[q + 1])), (60, 230, 60), 2)
        fr = frows[-1]
        cv2.putText(vis, f"#{p.index} {p.room}: own {fr['own_area_m2']:.0f} m2, GSD p90 {fr['gsd_p90_mm']} mm/px, {fr['crops']} crops (green); "
                    f"through glass {fr['through_glass_pct']:.1f} % (red), nearer camera {fr['nearer_camera_pct']:.1f} % (orange), tripod blue",
                    (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(str(img_dir / "equirect" / f"{p.index:02d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    C = pd.DataFrame(crow); C.to_csv(od / "crops.csv", index=False); FR = pd.DataFrame(frows); FR.to_csv(od / "per_camera.csv", index=False)
    log(f"audit and crops: {len(C)} crops; of {FR.own_area_m2.sum():.0f} m2 owned: tripod {FR.tripod_m2.sum():.1f}, through glass {FR.through_glass_m2.sum():.1f}, "
        f"nearer camera {FR.nearer_camera_m2.sum():.1f}, finer view {FR.finer_view_m2.sum():.1f} m2")

    np.savez_compressed(od / "tri_status.npz", V=M["V"].astype(np.float32), F=F.astype(np.int32), status=st, owner=own.astype(np.int16), ncore=ncore, nmargin=nmarg,
                        gsd_owner_mm=owng, gsd_best_mm=np.where(seen, bestg, np.nan).astype(np.float32), cls=cls, area=area.astype(np.float32),
                        pano_index=np.array([q.index for q in panos], np.int16))
    coverage = {"area_m2": round(float(A), 1), "pct": cov, "m2": cov_m2, "owned_by_more_than_one_camera_pct": overlap, "per_storey_pct": per_storey,
                "gap_rooms_m2": gap_rooms.reset_index().to_dict("records"),
                "owner_gsd_mm_on_covered_area": {"median": round(wq(owng[cv_ & np.isfinite(owng)], area[cv_ & np.isfinite(owng)], 0.5), 2),
                                                 "p90": round(wq(owng[cv_ & np.isfinite(owng)], area[cv_ & np.isfinite(owng)], 0.9), 2)}}
    (od / "coverage.json").write_text(json.dumps(coverage, indent=1))
    summ = {"coverage_pct": cov, "owned_by_more_than_one_camera_pct": overlap,
            "regions": int(len(main_r)), "region_gsd_p90_mm": {"median": round(float(main_r.gsd_p90_mm.median()), 2), "p90": round(float(main_r.gsd_p90_mm.quantile(0.9)), 2)},
            "regions_single_camera_within_2x": int((main_r.cameras_within_2x_gsd <= 1).sum()),
            "audit_m2": {"owned": round(float(FR.own_area_m2.sum()), 1), "tripod": round(float(FR.tripod_m2.sum()), 1), "through_glass": round(float(FR.through_glass_m2.sum()), 1),
                         "nearer_camera": round(float(FR.nearer_camera_m2.sum()), 1), "finer_view": round(float(FR.finer_view_m2.sum()), 1)},
            "crops": int(len(C)), "crops_per_camera_median": float(FR.crops.median()),
            "crop_fov_deg_median": [round(float(C.h_fov.median()), 1), round(float(C.v_fov.median()), 1)],
            "crops_equirect_box_ok_pct": round(100 * float(C.equirect_box_ok.mean()), 1), "own_px_outside_crops": int(FR.own_px_outside_crops.sum()),
            "params": {"min_flag_m2": MIN_FLAG_M2, "good_gsd_x": GOOD_GSD_X, "finer_x": FINER_X, "nearer_x": NEARER_X, "gate_deg": GATE_DEG, "min_piece_m2": MIN_PIECE_M2, "party_m": PARTY_M, "pano_w": PANO_W,
                       "z_tol": meshvis.Z_TOL, "close_it": meshvis.CLOSE_IT, "triangles": meshvis.TRIANGLES}, "seconds": round(time.time() - t0)}
    (od / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:7])
