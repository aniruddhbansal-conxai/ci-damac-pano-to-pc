"""Write a candidate depth model's merged 360 deg maps as <run>/phase2/depth/<sweep>.npz, the layout of p2_depth.py
(dist float16 (960, 1920), mask bool, model), so the pipeline runs on it unchanged.
mask: all True (the candidates have no validity output; sky and the view through glass are masked by p2_glass).
usage: python tools/depth_models/to_phase2.py data/T243_9Mjc534HGfP da3multi outputs/T243_F
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval import ROOT, merged  # noqa: E402

sys.path.insert(0, str(ROOT))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import Convention  # noqa: E402

MODEL_ID = {"da3multi_c": "depth-anything/DA3-LARGE-1.1, any-view, pano + 2 nearest panos of the storey, world poses, scale from the pano centres (tools/depth_models)",
            "da3multi": "depth-anything/DA3-LARGE-1.1, any-view, pano + 2 nearest panos of the storey, world poses (tools/depth_models)"}


def main(cap_dir, model, run):
    cap = load_capture(cap_dir); out = Path(run) / "phase2/depth"; out.mkdir(parents=True, exist_ok=True)
    conv = Convention(**json.loads((ROOT / "outputs/T243/phase1/calibration.json").read_text())["calibrated"]["convention"])
    for p in cap.panos:
        D, _ = merged(model, p.sweep_id, conv, p.tilt)
        np.savez_compressed(out / f"{p.sweep_id}.npz", dist=D.astype(np.float16), mask=np.isfinite(D) & (D > 0), model=MODEL_ID.get(model, model))
    print(f"{len(cap.panos)} depth maps -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
