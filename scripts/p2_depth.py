"""Phase 2.2a: MoGe-2 panorama depth for every pano of a capture (scale-free).

Writes outputs/<capture>/phase2/depth/<sweep_id>.npz with
  dist  float16 (960, 1920)  distance along each pixel ray, arbitrary global scale
  mask  bool                 MoGe validity (False = sky / infinite)
Skips panos already done. Shard with --shard k/n to run several workers.

usage: python scripts/p2_depth.py data/T243_9Mjc534HGfP outputs/T243 [--shard 0/3] [--batch 10]
(batch 10 needs ~15 GB GPU memory; use 4 to run two workers on one 24 GB GPU)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panopc.data import load_capture  # noqa: E402
from panopc.depth import MODEL_ID, PanoDepth  # noqa: E402


def main(capture_dir, out_root, shard="0/1", batch=10):
    k, n = (int(s) for s in shard.split("/"))
    cap = load_capture(capture_dir)
    out = Path(out_root) / "phase2" / "depth"
    out.mkdir(parents=True, exist_ok=True)
    todo = [p for i, p in enumerate(cap.panos) if i % n == k and not (out / f"{p.sweep_id}.npz").exists()]
    if not todo:
        return
    D = PanoDepth("cuda")
    for p in todo:
        t = time.time()
        dist, mask = D(p.image, batch=batch)
        tmp = out / f"{p.sweep_id}.tmp.npz"
        np.savez_compressed(tmp, dist=dist.astype(np.float16), mask=mask, model=MODEL_ID)
        tmp.rename(out / f"{p.sweep_id}.npz")
        print(f"#{p.index} {p.room}: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    shard = args[args.index("--shard") + 1] if "--shard" in args else "0/1"
    batch = int(args[args.index("--batch") + 1]) if "--batch" in args else 10
    main(args[0], args[1], shard, batch)
