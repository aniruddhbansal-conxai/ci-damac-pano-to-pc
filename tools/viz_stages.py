"""Visual walk-through of the baseline pipeline on a few panos (T243):

  1_matches_<a>_<b>.jpg        stage 1: keypoints matched between two neighbouring panos
  2_triangulation_<a>_<b>.jpg  stage 2: anchors in the pano (coloured by distance) + top view with rays
  3_depth_<p>.jpg              stage 3: pano, our metric depth, Matterport raycast depth (evaluation
                               only), difference, scatter, and a top view of the horizon ring
  4_meshes.jpg                 stage 4: fused mesh renders
  depth_vs_raycast.json        error statistics per pano and model

usage: python tools/viz_stages.py data/T243_9Mjc534HGfP outputs/T243 imgs/T243 a-b [a-b ...]
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, pixel_to_ray, ray_to_pixel  # noqa: E402
import p2_dense  # noqa: E402

W, H = 4096, 2048           # equirect size of the SDK renders
rng = np.random.default_rng(0)


def load_ctx(cap_dir, out_root):
    cap = load_capture(cap_dir)
    conv = Convention(**json.loads((Path(out_root) / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    sp = np.load(Path(out_root) / "phase2/sparse.npz")
    return cap, conv, sp


def metric(out_root, p, conv):
    scj = json.loads((Path(out_root) / "phase2/depth_scale.json").read_text())
    row = next(r for r in scj["panos"] if r.get("index") == p.index)
    D, valid, rays, model = p2_dense.metric_depth(p, conv, row, scj["params"][p.sweep_id], Path(out_root) / "phase2/depth")
    return D, valid, model


def small(img, w=2048):
    return cv2.resize(img, (w, w // 2), interpolation=cv2.INTER_AREA)


def label(img, text, scale=1.0):
    img = np.ascontiguousarray(img)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (0, 0), (tw + 20, th + 20), (0, 0, 0), -1)
    cv2.putText(img, text, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), 2)
    return img


def shared_obs(sp, i, j):
    """Anchors seen in panos i and j: point ids, pixel in i, pixel in j."""
    op, opn, oxy = sp["obs_point"], sp["obs_pano"], sp["obs_xy"]
    a = {pt: xy for pt, xy in zip(op[opn == i], oxy[opn == i])}
    b = {pt: xy for pt, xy in zip(op[opn == j], oxy[opn == j])}
    ids = np.array(sorted(set(a) & set(b)))
    return ids, np.array([a[k] for k in ids]), np.array([b[k] for k in ids])


def fig_matches(cap, sp, i, j, out):
    A, B = cap.panos[i], cap.panos[j]
    ids, xa, xb = shared_obs(sp, i, j)
    ia, ib = small(cv2.imread(str(A.image))), small(cv2.imread(str(B.image)))
    s = 2048 / W
    canvas = np.vstack([ia, np.full((40, 2048, 3), 255, np.uint8), ib])
    sel = rng.choice(len(ids), min(70, len(ids)), replace=False)
    for k, n in enumerate(sel):
        c = tuple(int(v) for v in cv2.applyColorMap(np.uint8([[(k * 37) % 256]]), cv2.COLORMAP_HSV)[0, 0])
        pa = (int(xa[n, 0] * s), int(xa[n, 1] * s)); pb = (int(xb[n, 0] * s), int(xb[n, 1] * s) + 1024 + 40)
        if abs(pa[0] - pb[0]) < 1024:                      # skip lines that wrap around the pano seam
            cv2.line(canvas, pa, pb, c, 1, cv2.LINE_AA)
        cv2.circle(canvas, pa, 5, c, 2); cv2.circle(canvas, pb, 5, c, 2)
    label(canvas, f"Stage 1: pano #{A.index} ({A.room})  -  {len(ids)} matched anchors, 70 shown", 0.9)
    cv2.putText(canvas, f"pano #{B.index} ({B.room}), {np.linalg.norm(A.center - B.center):.2f} m away", (10, 1024 + 40 + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.imwrite(str(out / f"1_matches_{A.index}_{B.index}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return ids, xa, xb


def fig_triangulation(cap, sp, i, j, out):
    A, B = cap.panos[i], cap.panos[j]
    ids, xa, xb = shared_obs(sp, i, j)
    X = sp["xyz"][ids].astype(float)
    # (a) anchors of pano A coloured by distance
    op, opn, oxy = sp["obs_point"], sp["obs_pano"], sp["obs_xy"]
    m = opn == i
    d = np.linalg.norm(sp["xyz"][op[m]] - A.center, axis=1)
    img = small(cv2.imread(str(A.image)), 2048)
    cols = (plt.get_cmap("turbo")(np.clip(d / 6, 0, 1))[:, :3] * 255).astype(int)[:, ::-1]
    for (x, y), c in zip(oxy[m] * (2048 / W), cols):
        cv2.circle(img, (int(x), int(y)), 3, tuple(int(v) for v in c), -1)
    label(img, f"Stage 2: {m.sum()} anchors seen in pano #{A.index}, colour = distance 0 (blue) - 6 m (red)", 0.8)
    # (b) top view: all anchors near A and B, the two cameras, rays of 4 example anchors
    fig, ax = plt.subplots(figsize=(10, 8), dpi=110)
    near = sp["xyz"][np.linalg.norm(sp["xyz"][:, :2] - (A.center[:2] + B.center[:2]) / 2, axis=1) < 7]
    near = near[np.abs(near[:, 2] - A.center[2]) < 2.0]
    ax.scatter(near[:, 0], near[:, 1], s=0.3, c="0.6", label="all anchors (±2 m height)")
    ax.scatter(X[:, 0], X[:, 1], s=2, c=np.linalg.norm(X - A.center, axis=1), cmap="turbo", vmin=0, vmax=6,
               label=f"anchors shared by #{A.index} and #{B.index}")
    ex = rng.choice(len(X), min(4, len(X)), replace=False)
    for k in ex:
        for C, col in ((A.center, "tab:blue"), (B.center, "tab:orange")):
            ax.plot([C[0], X[k, 0]], [C[1], X[k, 1]], color=col, lw=1)
        ax.plot(*X[k, :2], "k*", ms=10)
    ax.plot(*A.center[:2], "o", color="tab:blue", ms=10, label=f"camera #{A.index}")
    ax.plot(*B.center[:2], "o", color="tab:orange", ms=10, label=f"camera #{B.index}")
    ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=8); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"Top view: rays from both cameras meet at the triangulated anchor (black stars)")
    fig.tight_layout(); fig.canvas.draw()
    top = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3], cv2.COLOR_RGB2BGR); plt.close(fig)
    top = cv2.resize(top, (int(top.shape[1] * 1024 / top.shape[0]), 1024))
    canvas = np.hstack([img, np.full((1024, 20, 3), 255, np.uint8), top])
    cv2.imwrite(str(out / f"2_triangulation_{A.index}_{B.index}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])


def raycast_pixels(p, conv, hits, w, h):
    v = hits - p.center
    dist = np.linalg.norm(v, axis=1)
    x, y = ray_to_pixel(v / dist[:, None], w, h, conv, p.tilt)
    return np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1), dist


def fig_depth(cap, conv, out_roots, i, rc_dir, out, stats):
    p = cap.panos[i]
    hits = np.load(rc_dir / f"{p.sweep_id}.npz")["hits"].astype(float)
    res = {}
    for name, root in out_roots.items():
        D, valid, model = metric(root, p, conv)
        h, w = D.shape
        xi, yi, dr = raycast_pixels(p, conv, hits, w, h)
        ok = valid[yi, xi] & (dr > 0.3) & (dr < 8)
        e = D[yi, xi][ok] - dr[ok]
        res[name] = dict(D=D, valid=valid, xi=xi, yi=yi, dr=dr, ok=ok, e=e, model=model)
        bins = [(0, 2), (2, 4), (4, 8)]
        stats.setdefault(f"#{p.index} {p.room}", {})[name] = {
            "scale_model": model, "compared": int(ok.sum()),
            "abs_err_cm_median": round(float(np.median(np.abs(e))) * 100, 1),
            "abs_err_cm_p90": round(float(np.percentile(np.abs(e), 90)) * 100, 1),
            "rel_err_pct_median": round(float(np.median(np.abs(e) / dr[ok])) * 100, 2),
            "signed_err_cm_median": round(float(np.median(e)) * 100, 1),
            "abs_err_cm_by_distance": {f"{a}-{b} m": round(float(np.median(np.abs(e[(dr[ok] >= a) & (dr[ok] < b)]))) * 100, 1)
                                       for a, b in bins if ((dr[ok] >= a) & (dr[ok] < b)).sum() > 50}}
    r = res["MoGe-2"]; D, h, w = r["D"], *r["D"].shape
    cmap = plt.get_cmap("turbo")
    col = lambda z: np.ascontiguousarray((cmap(np.clip(z / 6, 0, 1))[..., :3] * 255).astype(np.uint8)[..., ::-1])
    rgb = small(cv2.imread(str(p.image)), w)
    ours = col(D); ours[~r["valid"]] = 40
    rc = np.full((h, w), np.nan, np.float32); rc[r["yi"], r["xi"]] = r["dr"]
    rcimg = np.full((h, w, 3), 40, np.uint8); m = ~np.isnan(rc); rcimg[m] = col(rc[m])
    diff = np.full((h, w), np.nan, np.float32); diff[r["yi"][r["ok"]], r["xi"][r["ok"]]] = r["e"]
    dimg = np.full((h, w, 3), 40, np.uint8); m = ~np.isnan(diff)
    dimg[m] = (plt.get_cmap("RdBu_r")(np.clip(diff[m] / 0.3 * 0.5 + 0.5, 0, 1))[..., :3] * 255).astype(np.uint8)[..., ::-1]
    rgb, ours, rcimg, dimg = (np.ascontiguousarray(a) for a in (rgb, ours, rcimg, dimg))
    for im, t in ((rgb, f"pano #{p.index} {p.room}"), (ours, f"our depth (MoGe-2, {r['model']} scale), 0-6 m; grey = dropped"),
                  (rcimg, "Matterport raycast depth (evaluation only), 0-6 m"),
                  (dimg, "ours - raycast: blue = too near, red = too far (+-30 cm)")):
        label(im, t, 0.8)
    grid = np.vstack([np.hstack([rgb, ours]), np.hstack([rcimg, dimg])])
    # scatter + horizon ring top view
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7), dpi=110)
    for name, c in (("MoGe-2", "tab:blue"), ("MoGe-1", "tab:orange")):
        q = res[name]; k = rng.choice(q["ok"].sum(), min(6000, q["ok"].sum()), replace=False)
        a1.scatter(q["dr"][q["ok"]][k], (q["D"][q["yi"], q["xi"]][q["ok"]])[k], s=1, alpha=0.3, c=c,
                   label=f"{name}: median |err| {np.median(np.abs(q['e'])) * 100:.1f} cm")
    a1.plot([0, 8], [0, 8], "k--", lw=1); a1.set_xlim(0, 7); a1.set_ylim(0, 7)
    a1.set_xlabel("Matterport raycast distance (m)"); a1.set_ylabel("our depth (m)"); a1.legend(markerscale=8)
    a1.set_title("Per-pixel depth: ours vs raycast")
    # horizon ring (|lat| < 1 deg) seen from above
    lat = (0.5 - (np.arange(h) + 0.5) / h) * 180
    band = np.abs(lat - 0) < 1.0
    vv, uu = np.nonzero(band[:, None] & np.ones((1, w), bool))
    rays = pixel_to_ray(uu, vv, w, h, conv, p.tilt)
    for name, c in (("MoGe-2", "tab:blue"), ("MoGe-1", "tab:orange")):
        q = res[name]; keep = q["valid"][vv, uu]
        P_ = p.center + q["D"][vv, uu][keep, None] * rays[keep]
        a2.scatter(P_[:, 0], P_[:, 1], s=0.5, c=c, label=f"ours {name}")
    hz = (np.abs(hits[:, 2] - p.center[2]) < 0.05) & (np.linalg.norm(hits[:, :2] - p.center[:2], axis=1) < 8)
    a2.scatter(hits[hz, 0], hits[hz, 1], s=0.5, c="k", label="Matterport raycast")
    a2.plot(*p.center[:2], "r^", ms=10, label="camera")
    a2.set_aspect("equal"); a2.legend(markerscale=10, fontsize=8)
    a2.set_title("Top view of the horizon ring (camera height): wall outline from each source")
    fig.tight_layout(); fig.canvas.draw()
    plot = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3], cv2.COLOR_RGB2BGR); plt.close(fig)
    plot = cv2.resize(plot, (grid.shape[1], int(plot.shape[0] * grid.shape[1] / plot.shape[1])))
    cv2.imwrite(str(out / f"3_depth_{p.index}.jpg"), np.vstack([grid, plot]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def fig_meshes(out_root, out):
    r = Path(out_root) / "phase2/dense/render"
    ims = [cv2.imread(str(r / f)) for f in ("building_mesh.png", "floor0_mesh.png", "floor1_mesh.png", "floor0_mesh_top.png")]
    ims = [label(cv2.resize(im, (1200, int(im.shape[0] * 1200 / im.shape[1]))), t, 0.9)
           for im, t in zip(ims, ("Stage 4: whole building (MoGe-2)", "floor 0 (cut 2 m above floor)", "floor 1", "floor 0, top view"))]
    hgt = max(im.shape[0] for im in ims)
    ims = [cv2.copyMakeBorder(im, 0, hgt - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for im in ims]
    cv2.imwrite(str(out / "4_meshes.jpg"), np.vstack([np.hstack(ims[:2]), np.hstack(ims[2:])]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(cap_dir, out_root, out_dir, pairs):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cap, conv, sp = load_ctx(cap_dir, out_root)
    roots = {"MoGe-2": out_root, "MoGe-1": out_root.rstrip("/") + "_moge1"}
    stats = {}
    for pr in pairs:
        i, j = (int(v) for v in pr.split("-"))
        fig_matches(cap, sp, i, j, out)
        fig_triangulation(cap, sp, i, j, out)
        for k in (i, j):
            if (Path(out_root) / "raycast" / f"{cap.panos[k].sweep_id}.npz").exists():
                fig_depth(cap, conv, roots, k, Path(out_root) / "raycast", out, stats)
    fig_meshes(out_root, out)
    (out / "depth_vs_raycast.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
