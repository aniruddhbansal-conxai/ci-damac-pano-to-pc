"""Angle crops that cover an owned mask on an equirect pano (optimal view).

choose_crops: 26 candidate views (90 deg, yaw every 45 deg x pitch -45 / 0 / 45, up, down); greedy: the view covering
most still-uncovered owned pixels (solid-angle weighted) until all are covered; each owned pixel goes to the chosen view
nearest to it; each crop is then re-centred and sized to exactly its pixels (yaw, pitch, h_fov, v_fov in the
pixel-sphere frame of panopc.sphere.view_rays), plus its lon / lat box on the equirect.
"""
import numpy as np

from panopc.sphere import pixel_lonlat


def crop_frame(yaw, pitch):
    """Forward, right (+lon), up of a view in pixel-sphere coordinates (as panopc.sphere.view_rays)."""
    yw, pt = np.radians(yaw), np.radians(pitch)
    Rp = np.array([[np.cos(pt), 0, -np.sin(pt)], [0, 1, 0], [np.sin(pt), 0, np.cos(pt)]])
    Ry = np.array([[np.cos(yw), -np.sin(yw), 0], [np.sin(yw), np.cos(yw), 0], [0, 0, 1]])
    R = Ry @ Rp
    return R[:, 0], R[:, 1], R[:, 2]


def crop_rays(yaw, pitch, hfov, vfov, width):
    """Unit rays (h, w, 3) of a pinhole crop with separate horizontal / vertical FOV, pixel-sphere coordinates."""
    fw, rt, up = crop_frame(yaw, pitch)
    tx, ty = np.tan(np.radians(hfov) / 2), np.tan(np.radians(vfov) / 2); height = max(2, int(round(width * ty / tx)))
    u = (np.arange(width) + 0.5) / width * 2 - 1; v = (np.arange(height) + 0.5) / height * 2 - 1
    U, Vv = np.meshgrid(u * tx, v * ty)
    r = fw[None, None] + U[..., None] * rt[None, None] - Vv[..., None] * up[None, None]
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def choose_crops(own, wpx):
    """own: (h, w) bool mask (own + margin). Returns a list of crops (dict) and the number of own pixels not covered."""
    h, w = own.shape
    yy, xx = np.nonzero(own)
    if len(yy) == 0:
        return [], 0
    lon, lat = pixel_lonlat(xx, yy, w, h)
    D = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1); sa = np.cos(lat)   # solid-angle weight
    cands = [(y, p) for p in (-45, 0, 45) for y in range(0, 360, 45)] + [(0, 90), (0, -90)]
    inside, axes = [], []
    for y, p in cands:
        fw, rt, up = crop_frame(y, p); z = D @ fw
        inside.append((z > 1e-6) & (np.abs(D @ rt) <= z) & (np.abs(D @ up) <= z)); axes.append(fw)
    inside = np.stack(inside); axes = np.stack(axes)
    unc = np.ones(len(D), bool); chosen = []
    while unc.any():
        gain = (inside & unc) @ sa
        k = int(np.argmax(gain))
        if gain[k] <= 0:
            break
        chosen.append(k); unc &= ~inside[k]
    # each pixel -> the chosen view nearest to it (among those containing it)
    cosang = D @ axes[chosen].T; cosang[~inside[chosen].T] = -2
    who = np.argmax(cosang, 1)
    crops = []
    for j, k in enumerate(chosen):
        m = who == j
        if not m.any():
            continue
        Dm = D[m]; y, p = cands[k]
        for _ in range(2):                                              # re-centre on the box of its pixels, twice
            fw, rt, up = crop_frame(y, p); z = Dm @ fw
            X, Y = (Dm @ rt) / z, (Dm @ up) / z
            c = fw + 0.5 * (X.min() + X.max()) * rt + 0.5 * (Y.min() + Y.max()) * up; c /= np.linalg.norm(c)
            y, p = float(np.degrees(np.arctan2(c[1], c[0])) % 360), float(np.degrees(np.arcsin(np.clip(c[2], -1, 1))))
        fw, rt, up = crop_frame(y, p); z = Dm @ fw
        hf = float(2 * np.degrees(np.arctan(np.abs((Dm @ rt) / z).max()))); vf = float(2 * np.degrees(np.arctan(np.abs((Dm @ up) / z).max())))
        lo, la = np.degrees(lon[m]), np.degrees(lat[m])
        lo_s = np.sort(lo); gaps = np.diff(np.r_[lo_s, lo_s[0] + 360]); g = int(np.argmax(gaps))   # lon box across the seam
        lon_min, lon_span = lo_s[(g + 1) % len(lo_s)], 360 - gaps[g]
        crops.append({"yaw": round(y, 2), "pitch": round(p, 2), "h_fov": round(max(hf, 1.0), 2), "v_fov": round(max(vf, 1.0), 2),
                      "own_px": int(m.sum() * wpx), "lon_min": round(float(lon_min), 2), "lon_span": round(float(lon_span), 2),
                      "lat_min": round(float(la.min()), 2), "lat_max": round(float(la.max()), 2),
                      "equirect_box_ok": bool(abs(p) <= 45 and lon_span < 180 and la.max() < 80 and la.min() > -80), "_pix": m})
    return crops, int(unc.sum())
