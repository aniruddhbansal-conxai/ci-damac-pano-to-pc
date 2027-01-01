"""Diagnose optimal-view v0 shapes: why are camera regions scattered rather than one compact patch?

Reads the P3_DUMP state of scripts/p3_views.py. Checks:
 A. per camera: owned area, number of separate patches, share in the largest patch
 B. self-bias: does a voxel's owner tend to be the pano whose depth created the voxel?
 C. surface thickness: occupied voxels along the normal within +-20 cm (1 = thin surface)
 D. score margin: second-best / best score (near 1 = choice is a coin toss)
 E. counterfactual owners: best camera by score alone, best by pure geometry (no visibility test)

usage: python tools/views_diag.py outputs/T243_D/views/diag/state.npz
"""
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

VOX = 0.05
z = np.load(sys.argv[1]); VX, VN, VK, vk, topS, topP, lab, VSRC, VNSRC = (z[k] for k in "VX VN VK vkeys topS topP lab VSRC VNSRC".split())
nv = len(VX); seen = lab >= 0
dims = vk.max(0) + 3; enc = lambda k: (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
code = enc(vk); o = np.argsort(code); cs = code[o]
def lookup(keys):
    c = enc(keys); i = np.clip(np.searchsorted(cs, c), 0, nv - 1); return np.where(cs[i] == c, o[i], -1)
E = []
for d in np.eye(3, dtype=np.int64):
    j = lookup(vk + d); ok = j >= 0; E.append(np.stack([np.where(ok)[0], j[ok]], 1))
E = np.concatenate(E)

def patches(labels):
    same = (labels[E[:, 0]] == labels[E[:, 1]]) & (labels[E[:, 0]] >= 0)
    _, rg = connected_components(coo_matrix((np.ones(int(same.sum())), (E[same, 0], E[same, 1])), shape=(nv, nv)), directed=False)
    rows = []
    for c in np.unique(labels[labels >= 0]):
        r = rg[labels == c]; sz = np.bincount(r)[np.unique(r)]
        rows.append((sz.sum(), (sz * VOX ** 2 >= 0.05).sum(), sz.max() / sz.sum()))
    return np.array(rows)

print("A. per camera (current assignment)")
A = patches(lab)
print(f"   owned area median {np.median(A[:, 0]) * VOX**2:.1f} m2; patches >= 0.05 m2 per camera median {np.median(A[:, 1]):.0f} (p90 {np.percentile(A[:, 1], 90):.0f});"
      f" largest patch holds median {100 * np.median(A[:, 2]):.0f} % of the camera's area")

print("B. self-bias")
own_src = (lab == VSRC)[seen].mean()
# expectation without bias: probability the owner is the main contributor if owner were picked among the visible top-K at random
nvis = (topP >= 0).sum(1)
print(f"   owner = pano whose depth created the voxel: {100 * own_src:.0f} %; voxels made by one pano only: {100 * (VNSRC[seen] == 1).mean():.0f} %;"
      f" median panos seeing a voxel (top-6 slots used): {np.median(nvis[seen]):.0f}")
one = (VNSRC == 1) & seen
print(f"   of single-pano voxels, owner = their creator: {100 * (lab == VSRC)[one].mean():.0f} %, seen only by their creator: {100 * (nvis[one] == 1).mean():.0f} %")

print("C. thickness along the normal (+-20 cm)")
samp = np.random.default_rng(0).choice(nv, 200000, replace=False)
th_s = np.zeros(len(samp), int)
base = VX[samp]; org = np.median(VX - (vk + 0.5) * VOX, 0)          # grid origin (voxel means sit near cell centres)
for s in np.r_[-4:5] * VOX:
    k = np.floor((base + s * VN[samp] - org) / VOX).astype(np.int64)
    th_s += lookup(k) >= 0
names = ["other", "wall", "floor", "ceiling", "stairs", "window", "door", "sky", "outdoor"]
for c in (1, 2, 3, 0):
    m = VK[samp] == c
    print(f"   {names[c]:8s} median {np.median(th_s[m]):.0f} voxels deep, >= 3 deep {100 * (th_s[m] >= 3).mean():.0f} %")

print("D. score margin")
r = np.where(topS[:, 0] > 0, topS[:, 1] / np.maximum(topS[:, 0], 1e-9), 0)[seen]
print(f"   2nd/best score: median {np.median(r):.2f}; within 10 % of best: {100 * (r > 0.9).mean():.0f} %; within 20 %: {100 * (r > 0.8).mean():.0f} %")

print("E. counterfactual assignments")
best = np.where(seen, topP[:, 0], -1).astype(int)
Bp = patches(best)
print(f"   score only (no smoothing): patches/camera median {np.median(Bp[:, 1]):.0f}, largest patch {100 * np.median(Bp[:, 2]):.0f} %")
C = z["centers"]
g = np.full(nv, -1)
for i in range(0, nv, 200000):                                  # pure geometry: cos/d to every camera, no visibility test
    v = C[None] - VX[i:i + 200000, None]; d = np.linalg.norm(v, axis=2)
    sc = np.abs((v * VN[i:i + 200000, None]).sum(2)) / d ** 2; sc[d > 8] = 0
    g[i:i + 200000] = np.argmax(sc, 1)
g = np.where(seen, g, -1); Gp = patches(g)
print(f"   geometry only (ignores walls/occlusion): patches/camera median {np.median(Gp[:, 1]):.0f}, largest patch {100 * np.median(Gp[:, 2]):.0f} %")
print(f"   current owner = geometric best: {100 * (lab == g)[seen].mean():.0f} %; best visible (top-1) = geometric best: {100 * (best == g)[seen].mean():.0f} %")
