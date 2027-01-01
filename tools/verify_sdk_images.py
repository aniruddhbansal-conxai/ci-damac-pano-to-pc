"""Check that each SDK-rendered equirect shows the scan position it is named after.

Compares every SDK image with the panorama stitched from that position's Model API cube faces:
best normalised correlation over all horizontal shifts (and mirrored). A mislabelled image
(captured before the viewer reached the position) scores far lower than a correct one.

usage: python tools/verify_sdk_images.py <sdk dir with equirect/> <api dir with skybox/> [--min 0.6]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stitch_skybox import stitch  # noqa: E402

W = 512


def gray(img):
    g = cv2.cvtColor(cv2.resize(img, (W, W // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = g[W // 8: W // 2 - W // 8]          # skip ceiling and tripod
    return (g - g.mean()) / (g.std() + 1e-6)


def score(a, b):
    """Best correlation over horizontal shifts (FFT), for b and mirrored b."""
    best = (-1.0, False, 0)
    fa = np.fft.rfft(a, axis=1)
    for mirrored in (False, True):
        bb = b[:, ::-1] if mirrored else b
        c = np.fft.irfft(fa * np.conj(np.fft.rfft(bb, axis=1)), n=W, axis=1).sum(0) / a.size
        s = int(c.argmax())
        if c[s] > best[0]:
            best = (float(c[s]), mirrored, s * 360.0 / W)
    return best


def main(sdk_dir, api_dir, min_corr=0.6):
    sdk_dir, api_dir = Path(sdk_dir), Path(api_dir)
    rows = []
    for f in sorted((sdk_dir / "equirect").glob("*.jpg")):
        faces_dir = api_dir / "skybox" / f.stem
        faces = [cv2.imread(str(faces_dir / f"skybox{i}.jpg")) for i in range(6)]
        if any(x is None for x in faces):
            rows.append({"id": f.stem, "corr": None, "status": "no faces"})
            continue
        c, m, s = score(gray(stitch(faces, 1024)), gray(cv2.imread(str(f))))
        rows.append({"id": f.stem, "corr": round(c, 3), "mirrored": m, "shift_deg": round(s, 1),
                     "status": "ok" if c >= min_corr else "MISMATCH"})
    bad = [r for r in rows if r["status"] != "ok"]
    cs = sorted(r["corr"] for r in rows if r["corr"] is not None)
    print(f"{len(rows)} images; correlation min {cs[0]:.2f}, median {cs[len(cs)//2]:.2f}; mismatches: {len(bad)}")
    for r in sorted(rows, key=lambda r: r["corr"] or -1)[:5]:
        print("  lowest:", r)
    (sdk_dir / "verify.json").write_text(json.dumps(rows, indent=1))
    return bad


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(1 if main(a[0], a[1], float(a[a.index("--min") + 1]) if "--min" in a else 0.6) else 0)
