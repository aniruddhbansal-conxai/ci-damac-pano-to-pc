"""Signed depth error at the Matterport raycast hits, drawn on the pano, for several runs (evaluation only).

Rows: runs. Columns: the pano's final own depth (scale fit + scale map + planes + consensus) and the fused surface.
Error = our distance - raycast distance, 0.3-8 m, glass left out; blue = too near, red = too far, clamped at +-20 cm.

usage: python tools/compare_runs_viz.py data/T243_9Mjc534HGfP runs/A/raycast imgs/T243/G 34,6,44 "E=MoGe-2 (E)=outputs/T243_E" "G=MoGe-1 (G)=outputs/T243_G"
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention, ray_to_pixel  # noqa: E402
import p2_dense as P2  # noqa: E402

W, H, CLAMP = 1024, 512, 0.20
CMAP = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#e6e6e6", "#c0392b"])     # two poles, neutral grey midpoint


def error_tile(p, run, rc_file, cap_img):
    run = Path(run); p2 = run / "phase2"
    conv = Convention(**json.loads((run / "phase1/calibration.json").read_text())["calibrated"]["convention"])
    scj = json.loads((p2 / "depth_scale.json").read_text()); row = next(r for r in scj["panos"] if r["index"] == p.index)
    D, valid = P2.metric_depth(p, conv, row, scj["params"][p.sweep_id], p2 / "depth")[:2]
    S = np.load(run / "surface/depth" / f"{p.sweep_id}.npz")["depth"]; h, w = S.shape
    gf = p2 / "glass" / f"{p.sweep_id}.npz"; glass = np.load(gf)["mask"] if gf.exists() else np.zeros((h, w), bool)
    hits = np.load(rc_file)["hits"].astype(float); v = hits - p.center; dr = np.linalg.norm(v, axis=1)
    x, y = ray_to_pixel(v / dr[:, None], w, h, conv, p.tilt); xi, yi = np.round(x).astype(int) % w, np.clip(np.round(y).astype(int), 0, h - 1)
    inr = (dr > 0.3) & (dr < 8) & ~glass[yi, xi]
    out = []
    for M, ok in ((D, valid), (S, S > 0)):
        m = ok[yi, xi] & inr; e = (M[yi, xi] - dr)[m]
        tile = (cap_img.mean(axis=2, keepdims=True).repeat(3, 2) * 0.35).astype(np.uint8)   # dark grey pano underneath
        tx, ty = (xi[m] * W // w), (yi[m] * H // h)
        sm, n = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)    # mean error per tile pixel
        np.add.at(sm, (ty, tx), e); np.add.at(n, (ty, tx), 1)
        k = np.ones((3, 3), np.float32)                                       # fill the gaps of the raycast grid
        sm, n = cv2.filter2D(sm, -1, k, borderType=cv2.BORDER_CONSTANT), cv2.filter2D(n, -1, k, borderType=cv2.BORDER_CONSTANT)
        has = n > 0; em = np.where(has, sm / np.maximum(n, 1e-6), 0)
        col = (CMAP(Normalize(-CLAMP, CLAMP)(np.clip(em, -CLAMP, CLAMP)))[..., :3] * 255).astype(np.uint8)
        tile[has] = col[has]
        out.append((tile, 100 * float(np.median(np.abs(e))), 100 * float(np.percentile(np.abs(e), 90))))
    return out


def main(cap_dir, rc_dir, out_dir, idx, runs):
    cap = load_capture(cap_dir); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for i in [int(s) for s in idx.split(",")]:
        p = next(q for q in cap.panos if q.index == i)
        img = cv2.resize(cv2.imread(str(p.image))[:, :, ::-1], (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        fig, axs = plt.subplots(len(runs), 2, figsize=(13, 3.35 * len(runs) + 0.6), squeeze=False)
        for r, (_, name, root) in enumerate(runs):
            for c, ((tile, med, p90), col) in enumerate(zip(error_tile(p, root, Path(rc_dir) / f"{p.sweep_id}.npz", img), ("final own depth", "fused surface"))):
                ax = axs[r, c]; ax.imshow(tile); ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                ax.set_title(f"{name}, {col}: median {med:.1f} cm, p90 {p90:.0f} cm", loc="left", fontsize=10, color="#191919")
        sm = plt.cm.ScalarMappable(cmap=CMAP, norm=Normalize(-100 * CLAMP, 100 * CLAMP))
        cb = fig.colorbar(sm, ax=axs, orientation="horizontal", fraction=0.03, pad=0.02, aspect=60)
        cb.set_label("signed error (cm): blue = too near, red = too far", fontsize=9, color="#666666")
        fig.suptitle(f"#{p.index} {p.room}: depth error at raycast hits", x=0.01, ha="left", fontsize=12, color="#191919")
        f = out_dir / f"compare_{i:02d}.jpg"; fig.savefig(f, dpi=110, facecolor="white", bbox_inches="tight"); plt.close(fig)
        print(f)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], [tuple(x.split("=", 2)) for x in a[4:]])
