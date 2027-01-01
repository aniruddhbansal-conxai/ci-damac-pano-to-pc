"""Semantic classes per panorama pixel with OneFormer (ADE20K, Swin-L, MIT licence on the model card).

The panorama is cut into 18 overlapping 100-degree views (8 at the horizon, 4 up and 4 down at 50
degrees, straight up, straight down), each segmented at 640 px; class votes are merged back onto the
1920x960 equirect, weighted towards each view's centre. Classes are grouped:
  0 other, 1 wall, 2 floor, 3 ceiling, 4 stairs, 5 window/glass, 6 door, 7 sky, 8 outdoor ground
Pipeline component (no Matterport data used).

usage: python tools/segment_pano.py data/T243_9Mjc534HGfP runs/seg/T243 [index ...]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panopc.data import load_capture  # noqa: E402
from panopc.sphere import render_view, view_rays  # noqa: E402

MODEL = "shi-labs/oneformer_ade20k_swin_large"
VIEWS = [(y, 0) for y in range(0, 360, 45)] + [(y, p) for p in (50, -50) for y in range(0, 360, 90)] + [(0, 90), (0, -90)]
FOV, SIZE, OUT = 100.0, 640, (1920, 960)
# keys must match this model's id2label names after split(",") + strip(): class 8 is "window " here
# (not "windowpane"); "glass" is "drinking glass" in ADE20K, so it is not mapped (fixed 2026-12-22)
GROUPS = {"wall": 1, "floor": 2, "ceiling": 3, "stairs": 4, "stairway": 4, "step": 4, "window": 5, "windowpane": 5,
          "door": 6, "screen door": 6, "sky": 7, "road": 8, "sidewalk": 8, "earth": 8, "grass": 8, "path": 8,
          "field": 8, "sand": 8, "dirt track": 8, "rug": 2, "land": 8}
NAMES = ["other", "wall", "floor", "ceiling", "stairs", "window", "door", "sky", "outdoor ground"]


def main(cap_dir, out_dir, only):
    cap = load_capture(cap_dir); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    proc = OneFormerProcessor.from_pretrained(MODEL)
    model = OneFormerForUniversalSegmentation.from_pretrained(MODEL).to("cuda").eval().half()
    lut = np.zeros(len(model.config.id2label), np.uint8)
    for i, name in model.config.id2label.items():
        for key in [n.strip() for n in name.split(",")]:
            if key in GROUPS:
                lut[int(i)] = GROUPS[key]; break
    print("mapped classes:", {model.config.id2label[int(i)]: int(g) for i, g in enumerate(lut) if g}, flush=True)
    W, H = OUT
    # each equirect pixel: votes per group, weighted by closeness to the view centre
    for p in cap.panos:
        if only and p.index not in only:
            continue
        f = out / f"{p.sweep_id}.npz"
        if f.exists():
            continue
        eq = cv2.cvtColor(cv2.imread(str(p.image)), cv2.COLOR_BGR2RGB)
        votes = np.zeros((len(NAMES), H, W), np.float32)
        for yaw, pitch in VIEWS:
            rays = view_rays(yaw, pitch, FOV, SIZE)
            img, ex, ey = render_view(eq, rays)
            inp = proc(images=img, task_inputs=["semantic"], return_tensors="pt").to("cuda")
            inp = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in inp.items()}
            with torch.no_grad():
                o = model(**inp)
            seg = proc.post_process_semantic_segmentation(o, target_sizes=[(SIZE, SIZE)])[0].cpu().numpy()
            g = lut[seg]
            t = np.arange(SIZE) + 0.5 - SIZE / 2
            wgt = np.exp(-((t[None, :] ** 2 + t[:, None] ** 2) / (0.5 * SIZE) ** 2))
            xi = (ex * W / eq.shape[1]).astype(int) % W; yi = np.clip((ey * H / eq.shape[0]).astype(int), 0, H - 1)
            np.add.at(votes, (g.ravel(), yi.ravel(), xi.ravel()), wgt.ravel())
        lab = votes.argmax(0).astype(np.uint8)
        conf = (votes.max(0) / np.maximum(votes.sum(0), 1e-6)).astype(np.float16)
        np.savez_compressed(f, label=lab, conf=conf, names=np.array(NAMES), model=MODEL)
        print(f"#{p.index} {p.room}: " + ", ".join(f"{NAMES[k]} {100 * (lab == k).mean():.0f}%" for k in range(len(NAMES)) if (lab == k).mean() > 0.01), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], {int(v) for v in sys.argv[3:]})
