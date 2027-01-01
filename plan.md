# Plan: point clouds from 360° panoramas (v5)

Updated 2026-12-17. Separate from `past_overall_plan.md` (v5), which centres on aligning repeated scans. This plan
centres on **turning the panoramas of one capture into a metric point cloud and mesh**. It takes
past_overall_plan.md's Phase 0–2 pipeline as the baseline, reproduces it, analyses each stage, and improves the
weak stages. Implementation details (scripts, parameters, files) are in
[`docs/pipeline_reference.md`](docs/pipeline_reference.md).

## 1. Goal and rules

**Goal:** a dense, coloured, metric point cloud and surface mesh of a villa from its 360° panoramas
and camera poses, plus the link between every pano pixel and the 3D point it sees.

| Input | Use |
|---|---|
| Panoramas / cube faces | Yes |
| Matterport camera poses, floor points, floor and room labels | Yes |
| Matterport raycasts on the viewer mesh (SDK) | **Evaluation only**, never in the pipeline |
| Matterport depth, mesh, MatterPak, E57 | No (paid, and the pipeline must stand alone) |

**Capture:** T243 (`9Mjc534HGfP`, 65 panos, 2 floors), the unit past_overall_plan.md used.

## 2. The pipeline in four stages

| # | Stage | What it does (baseline) | Output |
|---|---|---|---|
| 1 | Keypoints + matching | Distinctive points per pano, matched between neighbouring panos; matches kept only if they fit the known poses | Verified matches |
| 2 | Triangulation | Rays from each camera through matched points; their crossing point | Sparse metric 3D points ("anchors") |
| 3 | Depth | Mono depth per pano (relative scale), made metric by fitting it to the anchors' true distances | Metric depth map per pano |
| 4 | 3D model | Neighbour cross-check, then fusion into a cloud and a mesh | Point cloud + mesh |

**Focus:** stages 1–2 are accurate where they produce points, so they stay as they are. Their
**coverage** (where anchors exist) is tracked because it limits stage 3. Improvement work goes into
**stage 3** (depth) and **stage 4** (3D model).

### Baseline results and gaps per stage (past_overall_plan.md vs our rerun = run A, T243)

| Stage | past_overall_plan.md | Rerun (A) | Independent? | Gap |
|---|---|---|---|---|
| 1 | 200 verified pairs; epipolar error 1.4 px | 200 pairs; 1.42 px | No (consistency) | Wrong matches on repeated patterns can fit the epipolar line |
| 2 | 48,341 anchors, 0.79 px reprojection; 3-pano transfer 3.5 px; floor 1.6 cm vs floor point | 48,254; 0.79 px; 3.6 px; 1.6 cm | Transfer and floor: yes | Anchors only on texture: few on plain walls, ceiling, floor |
| 3 | MoGe-2, `sh2` scale: 2.2% median (held out) | 2.15% | Partly (alternate anchors held out) | Scale extrapolated where anchors are missing; 512-px views lose thin detail; no masks for glass, blow-outs |
| 4 | 6.36M points; 42 / 41 / 11% kept / rejected / unchecked; walls 2.9 cm; 5.31M triangles | 6.44M; 43 / 41 / 10%; 2.9 cm; 5.17M | No (consistency / in-sample) | Fusion precision not measured independently; rejected regions become mesh holes |

**Reproduction notes.** Original inputs were not accessible: T243 was re-rendered with the SDK script and
every image checked against the Model API cube faces (all 65 correct). Depth model: MoGe-1 (MIT); runs A–E
used MoGe-2. Open3D pinned to 0.19 (0.20 returns empty meshes).

## 3. Pipeline versions

Scored on 22 panos against Matterport raycasts (evaluation only); outputs in `outputs/T243*`,
comparison in `runs/compare_*.json`.

| Version | Idea | Raycast error median / p90 | Floor / wall median | 4–8 m median | Kept / rejected | Cloud / mesh |
|---|---|---|---|---|---|---|
| **A** | past_overall_plan.md baseline: SuperPoint + LightGlue, triangulation with Matterport poses, MoGe-2 depth scaled to anchors (`sh2`), neighbour check, TSDF | 6.8 / 46.5 cm | 4.6 / 5.9 cm | 20.3 cm | 43 / 41 % | 6.44 M / 5.17 M |
| **B** | A + main floor as a surface of known distance (segmentation + normals + height + connectivity, stairs excluded) and flat wall components positioned by the anchors inside them, both as virtual anchors in the scale fit; anchors > 8 m away or outside the building dropped (windows) | 5.4 / 31.0 cm | 2.9 / 4.6 cm | 18.8 cm | 48 / 34 % | 7.08 M / 5.63 M |
| **C** | B + keypoint correction (contrast mask before keypoint selection, LightGlue confidence ≥ 0.5) + window-glass masking (view through glass out of the scale fit and the cloud; panes as planes) + plane override after the scale fit (floor at camera height; flat vertical walls / doors / cabinets; only where the plane agrees with the depth) | 4.9 / 32.4 cm (outside glass 4.5) | 1.75 / 3.9 cm | 14.1 cm | 51 / 33 % | 6.62 M / 5.35 M |
| **D** | C + local depth refinement after the scale fit: a scale correction map per pano from its anchors (nearby anchors at similar depth), and cross-view consensus (median of the pano's own and its neighbours' depth of the same surface; plane pixels fixed). Points kept only thanks to the consensus tagged approximate | 3.6 / 26.6 cm | 1.6 / 2.9 cm | 8.4 cm | 77 / 12 % | 9.0 M / 6.6 M |

- **A:** good where anchors exist (4–5 cm in #29, #50), fails where they do not: far plain room ends 30–100 cm too far (#20, #26), ceilings worst; 41 % of points rejected, in whole regions.
- **B:** fixes the far plain ends (#20 20.5 → 3.4 cm, #26 15.0 → 7.5 cm), the floor and walls (p90 31 → 18 cm); anchor planes added on 2026-12-21 (before: 6.1 / 39.5 cm); first version regressed far range and stairs, fixed by floor v4 (segmentation-led, no floor anchors when standing on stairs). Not in B: the repeated-pattern filter (tested, flags mostly correct matches) and the planar check on scaled depth (tested: rescues wrong flat surfaces but hurts good ones unless gated; gated version rarely applies). Remaining: #0, #19 slightly worse than A; small bathrooms have little floor.
- **C, planes alone (intermediate, on B's anchors: 4.9 / 31.3 cm):** on the overridden pixels every plane source beats B (floor 2.3 → 1.1 cm, wall–floor-line direction 2.9 → 2.2, anchors spanning the wall 3.6 → 3.1, agreeing anchors 3.1 → 2.7); covers 73 % of floor and 41 % of wall pixels. The wall–floor line gives a good direction but a biased position (the floor mask stops a few px short of the edge; 1 px ≈ d²/h of distance), so its position comes from anchors or depth. Regressions: #26, #54 (+1 cm: position from B's depth / anchors), #24 Patio floor (+1.7 cm on its floor pixels). Not changed: ceilings, tilted surfaces, the neighbour check. Earlier scale-only variants of B (before planes): V3 floor–wall edge 5.6 / 37.1 cm, V4 storey height 6.1 / 38.8 cm, VP anchor planes (now in B). Parked: regularised / joint multi-pano scale model, ceiling (multiple levels, bulkheads), keypoint round (weak-keypoint filter, pair / view-angle limits, third-view check).
- **C, keypoint correction:** anchors within 2 % of the mesh 54.9 → 63.9 %, wrong matches 9.8 → 5.1 % (walls 6.6 → 1.4 %), 13 % fewer anchors; alone it barely changes depth (5.36 → 5.27 cm: B's scale fit already resists outliers), together with the planes it does (wall 4.06 → 3.65 cm, overall 4.89 → 4.58 cm). Keypoints on blank surfaces were JPEG 8×8 block edges and faint shading filling the 2048-per-view quota (42 % of keypoints). Not adopted: detection-score cut-off, blur, confidence ≥ 0.6 (depth worse), edge-along-epipolar filter. Regressions: #19, #46 (+2–3 cm). Next: window-glass mask, then pair / view-angle limits and the third-view check.
- **C, window glass:** the segmentation's window class was never mapped (model label "window ", fixed in runs/seg/T243_v2). Mask = window components + pixels beyond the surrounding wall + sky + glass sliding doors, plus anchors / pixels in each opening's sector more than 15 cm outside the wall plane (catches the lower panes the segmentation misses; growing the mask by depth spilled into ceilings and was dropped). Through-glass observations are dropped before the scale fit (16 k of 148 k; the anchor stays for panos that see it directly). Far range 17.8 → 14.1 cm, held-out anchors 1.77 → 1.36 %; on the same pixels outside glass 4.24 → 4.53 cm because of #49 / #50 (below). Pane pixels cannot be scored (raycasts pass through glass).
- **D, local refinement:** the 9-number scale per pano cannot follow local errors (half of the bad pixels were near anchors); a local correction map from the anchors fixes depth between anchors (held-out anchors 1.29 → 0.71 %), and the cross-view consensus moves each pano towards its neighbours' median on the same surface. Error 4.9 → 3.6 cm, far range 14.1 → 8.4 cm, ceilings 9.3 → 6.7 cm, rejected 33 → 12 %. Added points: 4.0 cm median, smooth (roughness 0.16 %) and consistent across views (spread 0.7 %), but 24 % > 10 cm → tagged approximate. Knob-removal test kept only knobs with effect (runs/C/metrics/knobs). Trusted planes (keep plane points the check rejects; tested on C: +0.9 M points, 89 % good) are held back to be tested with villa-wide planes.
- **Villa box (D):** neighbouring villas, street and roof strays seen over boundary walls are cut by a box along the villa's axes, its sides at the plot's boundary walls (found from the floor slice), top at the first-floor ceiling, bottom at the lowest camera floor; editable in `phase2/bounds.json` (tools/villa_bounds.py). Removes 0.49 % of points.
- **Scale model (parked) – logged cases:** #49 (1.7 → 7.1 cm) and #50: without the glass anchors the held-out test picks sh2 over a single scale, and sh2 extrapolates badly towards the masked window side; the held-out test (alternate anchors) cannot see extrapolation. #31 staircase: noisy fit in every variant.

### Findings, limitations and next steps by priority (after D; pick up from here)

Starting point: run D = `outputs/T243_D` (record `runs/D/RUN.json`), C = `outputs/T243_Cg`. Scoring:
`tools/compare_runs.py` (all pixels; exclude glass-mask pixels, raycasts pass through glass),
`tools/crossview_check.py` (added points), `tools/eval_planes_C.py` (plane sources), `tools/anchor_error_diag.py` +
`tools/kp_variants.py` (anchors), `tools/rejected_analysis.py` (neighbour-check status).

**Main finding:** depth is single-view (MoGe per pano); multi-view information used to only scale it (9 numbers)
and filter it (neighbour check). The biggest gains came from steps that correct depth locally with geometry or
other views: planes (C), the local scale map and the cross-view consensus (D).

**1. Current focus: point cloud and mesh for the optimal-view problem** (complete, consistent pano ↔ 3D mapping)

| Item | State | Next step |
|---|---|---|
| Completeness | D: rejected 12 %, unchecked 7 % (mostly "other", flat surfaces without a plane, regions one pano sees) | Confidence-tiered fusion: approximate / unchecked points kept with low weight, guarded by free space (no point in front of a verified surface seen by another pano) and building bounds; small holes filled from neighbouring pixels on the same surface |
| Consistency | Approximate points (15 % per pano): 4.0 cm median, smooth, consistent across views, but 24 % > 10 cm (common-mode errors agree) | Tag already written (`dense_approximate.ply`); weight them lower in the TSDF |
| Mapping pano ↔ 3D | Not built | Cast each pano pixel against our own fused mesh, so all panos map to the same surface |

**2. High: geometry (planes) – still exploitable**

| Item | Evidence | Next step |
|---|---|---|
| Villa-wide planes | Per-pano planes only; flat walls / ceilings without a plane = 28 % of what C still rejected | Cluster per-pano planes into shared surfaces, refit from all panos, apply to every pano before the check (`panopc/planes.py`, `scripts/p2_planes.py`) |
| Trusted planes | Tested on C: rejected plane points are as accurate as kept ones (89 % good); +0.9 M points; panes and grazing views excluded (streaks) | Test together with villa-wide planes, then integrate (`p2_dense.py --trust-planes`) |
| Ceilings | 6.7 cm in D (9.3 in C); ceiling planes tested on C: wall–ceiling line 7.2 → 6.3 cm on its pixels, levelled depth mixed | Keep the wall–ceiling-line source; heights shared through villa-wide planes; bulkhead faces as small walls |
| Segmentation | Two folders: `runs/seg/T243` (window class unmapped) feeds floor / scale hints / planes, `T243_v2` feeds glass | Move to v2 with the villa-wide planes |
| Code structure | Plane logic spread over scale-fit hints, overrides, glass panes, trusted planes | One surface module per pano / villa |

**3. Medium: non-planar surfaces ("other": furniture, stairs, railings, frames, outdoor)** – needed for precise
back-mapping of snags detected there

| Item | Evidence | Next step |
|---|---|---|
| Accuracy | "other" 9.6 cm median, p90 ~1.5 m in D; depth edges, thin structures, objects changed between scans | Break down by type first; MVS (photo-consistency with known poses) for textured mid-range regions (GPU cost); thin structures masked or accepted |
| Outdoor (garden, patio from outdoor panos) | Real geometry, but changes over time | Decide whether in scope for snags |

**4. Low: keypoints (saturated for depth)**

| Item | Evidence | Next step |
|---|---|---|
| Matching quality | Contrast mask + confidence 0.5: anchors within 2 % 55 → 64 %, but depth alone barely changed (5.36 → 5.27 cm): outliers cancel in the robust scale fit. Anchors matter more again in D (the local scale map uses individual anchors) | Only if needed: pano-pair / viewing-angle limits, third-view check, leave-one-out re-triangulation for 3+ view outliers (1.5 % of anchors, median 1.1 m off); semi-dense matcher for weak texture |
| Poses | Matterport poses as given; per-pano offsets ≈ 1.5 cm | Pose refinement only if the error budget needs it |

**5. Parked / cross-cutting**

| Item | Evidence | Next step |
|---|---|---|
| Scale model | Per-pano sh2 extrapolates badly where anchors are missing; held-out test cannot see it (#49 12.3 cm in D, #50, staircase #31) | Regularised / joint scale model; spatial-block held-out test |
| Glass | Lower panes of some tall glass doors missed at pixel level (anchors caught by the 3D rule); pane pixels unscoreable | Better glass segmentation if needed |
| Licences | SuperPoint weights non-commercial; OneFormer ADE20K data research-only | Swap one model at a time (ALIKED + LightGlue), same evaluation |
| Validation | All thresholds fitted on T243 | Run unchanged on a second villa |
| Redundant steps (low priority) | Local scale map: −1.0 cm on the pano's own depth (run E, 5.27 → 4.26 cm), but consensus and fusion come later and may absorb it; added together with consensus in D, so its effect on the final surface was never measured alone. Same question for consensus, the neighbour check before fusion, the plane hints in the scale fit and the scale / affine / sh2 selection (sh2 for 59 of 65 panos) | Leave-one-step-out from E: remove the step, rerun only the later steps (~6 min each), keep it only if the fused surface gets worse |

## 4. Analysis method (all stages)

Each stage gets three things:

1. **Metrics**, broken down by surface type (plain wall, textured, floor, ceiling, railing, glass,
   doorway edge), distance and viewing angle.
2. **Pictures** to see failures, not just count them.
3. **Failure catalogue:** about 20 fixed regions of T243 covering the edge cases (Section 7),
   followed through all four stages, so each failure is traced to the stage where it starts.

### References (there is no ground truth)

| Reference | Gives | Concern | Use |
|---|---|---|---|
| Matterport raycasts (viewer mesh, eval only) | Dense depth incl. plain walls, ≈25k points per pano | Simplified mesh: smooth, holes at glass, no thin rails | Main reference, after validation against anchors and floor points; excluded at depth jumps, glass, thin structures, > 6 m |
| Held-out anchors | Independent points on texture | None on plain surfaces | Region / view hold-out (not alternate ids) |
| Self-consistency tests | Leave-one-pano-out render, split halves, photometric warp | Not truth, but independent of the fit | Stage 4 precision, seams |
| Manual correspondences (later) | Points exactly at edge cases | 1–2 h per villa | If decisions stay unclear |

**Focus: our own data + visual inspection.** External datasets only if needed later: Matterport3D or
Stanford 2D-3D-S (360° panos with 3D ground truth, signed research terms); for depth-only checks,
ETH3D (laser ground truth, non-commercial; 3 indoor scenes already in `data/eth3d/`).

### Metrics and pictures per stage

| Stage | Metrics | Pictures |
|---|---|---|
| 1–2 | Per-match truth check (project the raycast point of a keypoint into the other panos: wrong > 10 cm / imprecise 2–10 cm / right spot); leave-one-view-out transfer error; anchor density per surface type; share of pano area within 0.5 m of an anchor; wrong-match rate on repeated patterns | Anchors on the pano coloured by error; coverage map (where anchors are missing) |
| 3 | Depth error vs raycasts and held-out anchors (median, p90, by surface type and distance); disagreement between neighbouring panos on the same surface; seam error at view borders; runtime | Depth and error heatmaps per pano; neighbour disagreement maps; seam close-ups |
| 4 | Accuracy and completeness vs raycasts; split-halves distance; wall thickness and flatness; thin-structure survival; floaters at depth jumps; points behind glass / below floor; leave-one-pano-out render vs photo | Top-down slices; dollhouse renders; cloud coloured by error; render-vs-photo pairs |

The result is one **scorecard per stage** (rows: surface types; columns: metrics). Each variant in
Sections 5–6 is scored against the baseline scorecard.

## 5. Stage 3 experiments: depth

Done and in the pipeline (no longer variants): MoGe-1 panorama mode, per-pano scale fit with floor /
wall hints (B), plane override (C), local scale correction map and cross-view consensus (D). Open variants:

| Variant | Question | Notes |
|---|---|---|
| D1 Face-wise at full resolution (2048-px cube faces or more overlapping views) | Does resolution recover thin structures and edges ("other")? | Seams between faces: merge or blend |
| D4 Regularised / joint scale model | Fix sh2 extrapolation where anchors are missing (#49, #50, #31) | Spatial-block held-out test for model choice |
| D5 Villa-wide planes in the depth (shared across panos) | Consistent walls / ceilings in every pano, planes where a pano found none | Next (high priority); ceiling heights from the wall–ceiling line |
| D6 Plane pixels as samples in the scale correction map | Do planes also correct the depth next to them? | Cheap; uses existing planes |
| D7 Weighted consensus (view quality: distance, incidence) instead of a plain median; iterated | Do close, head-on views pull the consensus to the right surface where neighbours share an error? | Cheap |
| D8 MVS where textured (seeded by D's depth + normals) | Precise depth on furniture, stairs, frames for snag back-mapping | COLMAP PatchMatch or similar; GPU time |

Masks (tripod, sky, glass) apply to all variants.

## 6. Stage 4 experiments: 3D model

Done: neighbour check + voxel cloud + TSDF (baseline), joint correction of depth maps before fusion (consensus, D),
trusted planes (tested on C, held back for D5). Open variants:

| Variant | Question | Notes |
|---|---|---|
| F1 Confidence-weighted TSDF | Verified points over approximate ones; close, head-on views over far, grazing ones | Open3D integrates per image without per-pixel weights: integrate tiers in separate passes / verified twice |
| F2 Grazing views and mixed pixels out of the TSDF | Fewer smeared floors / ceilings and edge blobs? | Cheap; incidence cos threshold |
| F3 Villa-wide planes + snapping in fusion | Single-layer, flat walls / floors / ceilings in the mesh | With D5 and trusted planes |
| F4 Free-space and building-bound guards; hole filling from neighbouring pixels | Complete surface for the best-view problem without impossible geometry | Current focus |
| F5 Mesh post-processing (small components, Taubin smoothing, hole filling) | Cleaner mesh at low cost | Keeps shape; check edges |
| F6 Screened Poisson from the cloud (normals from depth) vs TSDF | Watertight, smoother mesh; does it invent surfaces in holes? | Trim by point density |
| F7 Visibility-based meshing (graph cut, OpenMVS style) | Sharper edges at doorways | Needs clean points |
| F8 Gaussian splatting with depth / normal / plane priors (2DGS / PGSR via `gsplat`) | Global fit to all images more consistent than fusion? | Slow per scene; gsplat Apache-2.0 |
| F9 Pano ↔ mesh mapping by casting rays against our own mesh | Every pano maps to the same surface (needed for the best-view problem) | Current focus |

## 7. Edge-case failure catalogue

About 20 regions in T243, each followed through stages 1–4 with pictures and numbers.

| Case | What to look for | Likely stage |
|---|---|---|
| Plain wall, ceiling, light floor tiles | Anchors missing (1–2); scale off (3); doubled surface (4) | 2–3 |
| Thin railings | Lost at 512 px (3); floaters (4) | 3–4 |
| Doorways, depth jumps | Mixed pixels, smear between rooms | 3–4 |
| Glass, mirrors | Points behind glass | 1–4 |
| Glossy floor reflections | Points below floor | 2–4 |
| Tripod area, blown-out windows | Points from masked pixels | 3 |
| Repeated patterns (tiles, cladding) | Wrong matches | 1 |
| People, doors changed between panos | Ghost geometry | 4 |
| Long range through openings | Error vs distance | 3–4 |

## 8. Order and review points

| # | Work | Review |
|---|---|---|
| 1 | Finish reproduction: stages 3–4 | Numbers vs baseline |
| 2 | Raycast reference sampled and validated | Raycast vs anchors, floor |
| 3 | Baseline scorecards per stage + failure catalogue | Where failures start |
| 4 | Stage 3 variants (D1, D4, D5 first; D6, D7 as needed) | Stage 3 scorecard vs baseline |
| 5 | Stage 4 variants (F1, F2, F3 first; F4–F6 as needed) | Stage 4 scorecard vs baseline |
| 6 | Best combination on a second villa | Settings hold? |

## 9. Notes
- **Licences:** SuperPoint weights (stage 1) are non-commercial; the final pipeline needs a permissive
  keypoint model (e.g. ALIKED or DISK, to check). LightGlue Apache-2.0. Depth: MoGe-1, code and weights MIT.
- **Model names:** past_overall_plan.md's T242 is `JnZ4DTK91pF`, T245 `tLbJG85wAux`. The account's "T242"
  (`bT1R4YhN3WL`, 2026-11-16) and "T245 IBEZA" (`JEk6URcTEer`, 2026-12-08) are other captures, possibly
  re-scans of the same units (candidates for alignment tests). To confirm.
- **Capture order:** no timestamps; scan numbers give the order of scan points (about 2.2 m apart).
- **Machine:** 2× RTX 4090, shared; disk about 110 GB free.

## 10. Open questions
1. Viewer for results: CloudCompare / PLY files, or a browser viewer to share?
2. Second villa: T240 (3 floors) or T245?
3. Are the newer "T242" / "T245 IBEZA" models re-scans of the same units?

## 11. Downstream use (after this plan)
- **Localising snags:** detection on a cube face → pixels → 3D point, surface, room; merge across
  panos. Replaces the SDK raycast step and ray-meeting heuristics in lens-qaqc-analyser.
- **Alignment across dates:** past_overall_plan.md Phase 3 (image method A2) on real repeat captures.
