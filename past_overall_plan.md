# Plan: point clouds from panoramas, aligned across repeated scans (v5)

Agreed 2026-12-01.

## 1. Starting point

**Data** (`data/`): 4 Matterport captures of Damac Lagoons (T240, T242, T243, T245), 322 panos.
- Each pano is a 4096×2048 equirectangular image.
- Metadata per pano: position in metres, floor point under the camera, rotation, floor, room, walk-graph neighbours.
- T240 and T245 have 3 floors; T242 and T243 have 2.
- Each capture uses one level coordinate frame (y-up). Camera height is about 1.47 m.
- Panos were rendered facing one fixed world direction; this convention must be checked.

**Decisions**

| Topic | Decision |
|---|---|
| Camera positions | Trusted within a scan. Pano locations differ between scans; each scan has its own origin |
| Alignment unknowns | 4: rotation about the vertical, plus x, y, z. Scale and tilt only checked |
| Reference frame | First scan |
| Accuracy target | As small an error as possible; measure what is reached |
| Round 1 alignment basis | Point clouds and our own dollhouse mesh, plus image matching to sparse 3D points |
| Floor plans (DXF, top-down image) | Round 2 of experiments |
| Matterport mesh / MatterPak / E57 | Not used (locked, no paid unlock) |
| Real repeat scans | None available; testing is synthetic |
| Semantic labels | Optional; structure found by geometry by default |

**Hardware:** 2× RTX 4090. New conda environment `pano-pc`; existing environments untouched.

## 2. Approach

```
Each scan: panos + Matterport positions
   ├─► sparse 3D points (triangulated with Matterport positions, image descriptors kept)
   ├─► dense point cloud (panoramic depth, scaled to sparse points, consistency-filtered)
   └─► dollhouse mesh (TSDF surface from the dense depth) + plane/structure extraction

New scan ─► Method A: images → reference sparse 3D points
         ─► Method B: dense cloud → dense cloud (global registration)
         ─► Method C: dollhouse mesh → dollhouse mesh
                 └─► compare / combine ─► ICP refinement ─► graph over scans ─► aligned clouds in first-scan frame
```

## 3. Phases

### Phase 0 – Environment
- Conda env `pano-pc`: recent torch, open3d, opencv, pycolmap, LightGlue/ALIKED/SuperPoint, RoMa, panoramic depth model, TEASER++ (or open3d RANSAC), FPFH.

### Phase 1 – Loading and checks (review: projection overlays)
1. Loader for `panos.json`; conversion between y-up (SDK) and z-up (Model API) frames.
2. Pixel-to-ray mapping with the fixed-direction convention. Fine-tune angular offsets (`lon0`, `lat0`) to sub-pixel accuracy by minimising the error of features matched between neighbouring panos.
3. Check: project neighbouring cameras and their floor points into each pano; save overlays.
4. Masks: tripod (bottom of image), sky, people.
5. Odd records: pano on floor −1 (T242), mislabelled floor-3 pano (T245), panos with no floor name.

### Phase 2 – Building each scan (review: cloud, mesh, sparse points)
1. Sparse 3D points: full-resolution cube faces, match between walk-graph neighbours plus nearby panos, triangulate, refine only the points with Matterport positions held fixed. Keep descriptors. Report reprojection error (measures Matterport position accuracy).
2. Dense depth: panoramic metric depth model (DAC / UniK3D / MoGe-2, choose by agreement with sparse points). Fit per-pano scale and offset to sparse points and each pano's own camera height (see Phase 1 findings). Keep per-pixel confidence.
3. Consistency filter between neighbours; cap depth at about 6–8 m; cap the agreement tolerance at 10 cm (see Phase 2 findings).
4. Dense point cloud per floor, then combined; keep colour, floor, room, confidence per point.
5. Dollhouse mesh: TSDF (1–2 cm voxels) and mesh extraction. Also a simplified structural mesh (planes for slabs, walls, ceilings). No hole filling.
6. Structure by geometry: large planes and vertical surfaces spanning most of the storey height.
7. Record model versions and parameters per scan.
8. Export PLY (cloud and mesh), per floor and whole scan, z-up.

### Phase 3 – Alignment experiments (round 1)
All methods solve the 4-unknown transform.
1. **Method A – images to sparse 3D points:** rotation-invariant image retrieval (DINOv2/MegaLoc), matching on structure pixels (LightGlue/RoMa), spherical PnP + RANSAC per pano, one robust transform across all panos. Check rotation equals one constant horizontal image shift.
2. **Method B – dense cloud to dense cloud:** FPFH + TEASER++/RANSAC on structure points (rotation about vertical only), then confidence-weighted point-to-plane ICP with repeated removal of changed regions.
3. **Method C – dollhouse to dollhouse:** same on the TSDF mesh; variant using the simplified structural mesh (plane to plane).
4. **Combined:** Method A as the start, refined by ICP from Method B or C.
5. Per-floor transform check.
6. Many scans: register to first scan and previous scan; graph optimisation with first scan fixed; loop checks.
7. Accept/reject thresholds; failures to manual review.

Choose the default method from Phase 5 scores (rotation/translation error, robustness to small overlap and to changes).

### Phase 4 – Outputs
- `outputs/<building>/<scan-date>/`: cloud and mesh per floor and whole scan, in first-scan frame and own frame.
- `registry.json`: transform, uncertainty, quality metrics, method, pipeline versions.
- `add_scan` command. Optional change maps.

### Phase 5 – Testing (synthetic)
1. Split each capture into two overlapping pano sets (interleaved, by area, by floor section); apply a known transform to one; process independently through Phases 2–3; measure error.
2. Harder versions: less overlap, photometric changes, inserted clutter / removed objects, depth noise.
3. Accuracy limit from sparse-point reprojection errors and per-floor transform consistency.
4. Stress test without ground truth: align T240↔T245 and T242↔T243 (same villa type, different units) to see whether global registration is fooled by near-identical layouts.

### Phase 6 – Round 2 (deferred)
- Fetch Matterport floor plans (DXF, top-down image) via the API, after asking.
- Floor-plan alignment: 2D wall-map registration per floor, height from floor levels. Compare with round 1 winner.

## 4. Optional add-ons
- Semantic structure labels (`oneformer`), if clutter biases alignment.
- MASt3R / MapAnything matching, if feature matching fails on plain walls.
- Fixed targets (AprilTags) on site, for ground truth on real scans.

## 5. Risks and limits
- Synthetic tests are optimistic (same capture, alignment, lighting and site state). Get one real repeat scan early, even of one floor.
- Hard accuracy limit: Matterport's own position error plus pixel-to-ray accuracy (measured in Phases 1–2).
- Methods B and C rest on depth estimates with about 2–10 cm error.
- Large changes between visits can defeat Method A.
- Repeated or mirrored house types can make global registration lock onto the wrong match.

## 6. Phase 1 findings (T243, 2026-12-01)

**Pixel-to-ray model** (`panopc/sphere.py`, `panopc/data.py`). The model inherited from lens-qaqc-plumbline-runner is wrong for geometry in two ways:
- The panoramas are **mirrored** relative to the right-handed world frame: `lon_sign = -1`.
- The panoramas are **not levelled**: each carries its scan's tilt (about 1–2°). World ray = `tilt @ pano ray`, with `tilt = R_quat @ Rz(heading(R_quat))^T` (quaternion from `panos.json`, Model API frame, z up).
- Calibrated offsets: `lon0 = 270.20°`, `lat0 = -0.773°`.

| Model | Median epipolar error | Within 3 px |
|---|---|---|
| Earlier repo (`lon_sign +1`, no tilt) | 50 px | 5% |
| Mirrored, no tilt | 9 px | 20% |
| Mirrored + tilt + calibrated | 1.4 px (≈0.12°) | 80% |

Measured on 261k verified matches across 199 neighbour pairs (SuperPoint + LightGlue on 12 perspective views per pano; metadata-free RANSAC filter).

**Review checks** (`outputs/T243/phase1/checks/`):
- A. Old vs new model: new curves pass through the matched points; old ones miss by tens of pixels.
- B. Three-pano transfer: points triangulated from two panos land on the same physical point in a third. Far features 1–2 px; near floor features 5–9 px (1 cm position error at 1 m ≈ 6 px). Median 3.5 px for parallax > 20°.
- C. Floor height: triangulated floor vs Matterport floor point, 55 panos: median |diff| 1.6 cm, p90 3.7 cm, 60% within 2 cm, systematic offset −1 cm.

**Matterport pose consistency.** Extra rotation each pano wants: median 0.10° yaw, 0.22° tilt.

**Flagged panos (T243):**
- #15 Store (1.7° yaw / 1.1° tilt), #6 Store (1.0° tilt), #58 Walk-in Closet (0.7°): tiny rooms; pose or weak geometry.
- #54 Bedroom 1: Matterport floor point 14 cm too high (triangulated floor matches the storey within 1.5 cm).
- #44 Bathroom 1: floor point 48 cm above storey (raised shower/bath step?).
- #22 Patio: −17 cm (outdoor step).

**Data notes:**
- Camera height varies: ≈0.69 m in small rooms, ≈1.3 m on stairs, ≈1.47 m elsewhere, ≈1.6 m on roofs. Use each pano's own `center − floor_point`, never a constant.
- Floor labels: T242 #0 (floor −1) and T245 #1 (labelled floor 3, "Bathroom 4") both belong to floor 0.
- Matcher outliers concentrate on repeated patterns (stone cladding, railings, tiles), glass and stairs. Metadata-free RANSAC on few-match pairs can accept wrong models (8 worst pairs: stairs/corridors, 30–70 matches). Phase 2 verifies with the known poses instead.
- **Reflections:** glossy floor tiles and glass produce features that triangulate below the floor or behind windows. Phase 2 depth and fusion must filter them.
- Disk: about 22 GB free on `/`.

## 7. Phase 2 findings (T243, 2026-12-07)

**Sparse 3D points** (`scripts/p2_sparse.py`, `outputs/T243/phase2/sparse.*`). Pairs: walk-graph neighbours plus same-floor panos within 4.5 m (531 pairs); matches verified against the known poses (epipolar error < 3 px). 48,341 points, 152k observations, reprojection error median 0.79 px (p90 1.77 px), median parallax 28°. 97.6% within the camera area + 3 m; 90 points below the floor (reflections).

**Dense depth** (`panopc/depth.py`, `scripts/p2_depth.py`). MoGe-2 (`Ruicheng/moge-2-vitl-normal`, repo commit `0744441`) in panorama mode: 20 views of 512 px, merged by log-depth-gradient least squares into 1920×960. The merged map has **no metric scale**; each pano is scaled to the sparse points (`scripts/p2_scale.py`). Held-out error (fit on even point ids, tested on odd):

| Scale model per pano | Median error | p90 |
|---|---|---|
| One scale | 3.9% | 26.8% |
| Scale + depth-dependent stretch | 4.2% | 28.0% |
| Scale varying with view direction (`sh2`, 9 parameters) | 2.2% | 17.8% |

- `sh2` is best overall (typical 6 cm per pano), but worse than one scale on a few panos (#48 Bedroom 2: 13.9% vs 2.6%). The dense cloud uses each pano's best held-out model (51 `sh2`, 13 one scale, 1 stretch).
- Raw scale factors vary 1.0–2.3 between panos: per-pano scaling is required.
- Worst panos: #48 Bedroom 2, #63 Garage, #47 Corridor, #23/#22 Patio (glass, outdoor, long range).
- Floor check (scaled depth, densest 2 cm band within ±25 cm of Matterport's floor point, stairs excluded): median 1.3 cm, |diff| median 2.5 cm, p90 18 cm. A fixed image band under the camera gave 37 cm p90: it measured counters, beds and bathtubs, not depth error.
- Runtime: the model takes seconds per pano on the GPU; the merge is CPU-bound (40 s–15 min per pano depending on machine load). Batch 10 views ≈ 15 GB GPU; use `--batch 4` when sharing a GPU.

**Dense cloud and dollhouse** (`scripts/p2_dense.py`, `outputs/T243/phase2/dense/`). Neighbour cross-check: each point projected into up to 8 panos within 6 m; *agree* = depth matches within 5% of depth (3–10 cm); *contradict* = neighbour sees through the point. Keep if agree ≥ 1 and agree > contradict. Agreement counts only from neighbours viewing the point at least 5° apart.

Far walls were smeared into 10–30 cm fans in the first build. Cause: a 5%-of-depth tolerance allows 40 cm at 8 m, and nearby panos look along almost the same ray, so depth errors along the ray pass the check. Variants (`scripts/p2_sharpness.py`; wall thickness = std across a local plane within 25 cm, wall band 0.3–2.0 m; coverage = share of the first build's 5 cm cells kept):

| Variant | Wall thickness median / p90 | Spots > 5 cm | Coverage |
|---|---|---|---|
| First build (8 m, 5% tolerance) | 3.92 / 6.82 cm | 32% | 100% |
| Range 5 m + no grazing views (cos ≥ 0.3) | 3.40 / 6.35 | 25% | 81% |
| Range 4 m + no grazing views | — | — | 69% |
| **Tolerance capped at 10 cm + 5° rule (chosen)** | **2.94 / 5.97** | **19%** | **82%** |
| Tolerance capped at 6 cm + 5° rule | 2.11 / 5.64 | 15% | 67% |

Range and viewing-angle limits cost coverage for little gain; capping the tolerance is the fix. The 6 cm version is kept as an extra input to test in Phase 3.

Chosen build: 6.36M points at 1 cm (floor 0: 3.47M, floor 1: 2.88M); 42% of each pano's points kept (median; p10 21%), 41% rejected, 11% unchecked (`dense_unverified.ply`). Sparse points seen by ≥ 3 panos lie 1.2 cm from the dense cloud (median; p90 12.6 cm, 82% within 5 cm), partly in-sample because the depth scale was fitted to them. TSDF mesh: 2 cm voxels, 10 cm truncation, 6 cube faces per pano, fragments under 500 triangles removed; 5.31M triangles (floor 0: 3.16M, floor 1: 2.15M). Full build 69 s on an unloaded machine. The first build is kept as `phase2/var_baseline/`.

Review slices (`dense/slice_floor*.png`): interior walls 2–4 cm thick with sparse points on them. Remaining smear sits mostly at outer walls and just outside them (surfaces seen through glass from far away).

Weak panos: #64 UNLABELLED (one neighbour), #10 Bedroom and #51 Bedroom 1 (66–74% rejected: mirrors or glass?), #50 Bedroom 2 (63% unchecked).

**Not done yet in Phase 2:** simplified structural mesh (planes), structure extraction by geometry, per-scan version record. Pending until Phase 3 shows they are needed.

**Machine:** shared; other users' jobs can push it into swap, slowing numpy 10–50×. Disk: about 150 GB free on `/`.

## 8. Build order and review points
1. Phase 0 + Phase 1 on T243 → review overlays and pixel-to-ray fine-tuning. **Done 2026-12-01.**
2. Phase 2 on T243 → review cloud, mesh, sparse points. **Done 2026-12-07** (far-wall smear fixed by capping the tolerance).
3. Phases 3 + 5 on T243 splits → review comparison table. **Run 2026-12-08** (section 9); default method pending review.
4. Run on T240, T242, T245; build `add_scan`.
5. Phase 6.

## 9. Phase 3 + 5 findings (T243 splits, 2026-12-08)

**Synthetic splits** (`scripts/p5_split.py`, `data_splits/T243/`, `outputs/T243_splits/splits.json`). T243 is split into halves A (reference) and B. B gets a random 4-DoF transform: yaw 0–360°, x and y within ±20 m, z within ±0.5 m; three seeds per split. B's equirects, depth maps and keypoints are rolled by the yaw, so B looks like a scan taken with a different heading. Each half is rebuilt on its own through Phase 2 (`scripts/p5_build.sh`). Pano #59 has too few sparse points in 6 of the 12 halves and is skipped there.
- **interleaved:** even and odd panos; both halves cover the whole building.
- **area50:** split along the long axis; the middle 50% is shared (interleaved), and the two ends are exclusive to one half each.
- **area25:** the same with only the middle 25% shared.

**Methods** (`scripts/p3_align.py`, `panopc/align.py`, `panopc/retrieval.py`; all solve yaw + x, y, z):
- **A1:** DINOv2 retrieval (8 horizon views per pano; top 5 A panos per B pano over all view shifts), then SuperPoint + LightGlue on view pairs. Matched keypoints are lifted to each half's sparse points, then 2-point RANSAC + MSAC at 10 cm.
- **A2:** A1, then refined by minimising B's camera-ray angle to A's sparse points (0.3° threshold).
- **B / B06 / C:** wall-map global search on the dense cloud, the 6 cm dense variant and the mesh respectively. Wall points are rasterised top-down; yaw is swept and x, y found by FFT cross-correlation; z comes from height histograms. Then 4-DoF point-to-plane ICP.
- **A1+ICP / A2+ICP:** image result refined by the same ICP on the dense cloud.

Pass = yaw error < 0.1° and RMS < 2 cm over B's sparse points.

| Method | interleaved (3 seeds) | area50 (3) | area25 (3) |
|---|---|---|---|
| A1 | 3/3: 0.66–0.74 cm, ≤ 0.021° | 3/3: 0.69–0.79 cm, ≤ 0.022° | 0/3: 2.1–2.7 cm, 0.17–0.23° |
| **A2** | **3/3: 0.25–0.30 cm, ≤ 0.019°** | **3/3: 0.58–0.69 cm, ≤ 0.036°** | 0/3: 1.8–2.1 cm, 0.13–0.15° |
| B / B06 / C | 0/3: right basin, 2.8–3.9 cm, 0.20–0.27° | 0/3: rotated 180° | 0/3: rotated 180° (B06 seed 0: 91°) |
| A1+ICP / A2+ICP | 0/3: 3.0–3.2 cm, 0.23–0.25° | 0/3: 9.5–12.7 cm, 0.67–0.95° | 0/3: 10–12.8 cm, 0.68–0.86° |

- **Image methods are the only ones that work.** A2 is best everywhere; z error is ≤ 0.2 cm.
- **area25** converges to the right transform but misses the threshold. The shared strip is narrow, so yaw is weakly constrained, and B's far end sits 10–15 m from the strip (camera max error 3.5–5 cm).
- **Retrieval fix:** the first run picked one global view shift for the whole scan. On area25 seeds 0 and 1 it was 180° wrong, which led to a solution one storey down (z −3.35 m). Ranking A panos by their best similarity over all shifts and matching all view pairs fixed it; the area25 errors went from 1639 cm to about 2 cm. First-run results: `phase3/results_run1_globalshift.json`.
- **FPFH cross-scan matching is unusable:** only 0.01–0.1% of matches are correct (independent depth errors and clutter). It was replaced by the wall-map search.
- **The wall map finds the right basin only with full coverage.** With partial coverage it locks onto a 180° rotation: the building's wall layout is close to symmetric under a half turn.
- **ICP makes every result worse.** Started from the true transform, ICP drifts to about 3 cm / 0.25°, because the two halves' dense clouds disagree by about 1 cm in a systematic way (independent per-pano depth scales). With partial overlap this becomes 10–13 cm. A 3 cm radius alone stays near 0.9 cm, which is still worse than A2. Dense geometry should not refine image results.
- **Runtime per pair** (shared machine): A 80–140 s (interleaved), 190–340 s (area50), 210–740 s (area25); dense methods 50–150 s.

**Not done yet in Phase 3/5:** per-floor transform check, accept/reject thresholds, multi-scan graph, harder tests (photometric changes, clutter, depth noise), and the near-identical-units stress test.