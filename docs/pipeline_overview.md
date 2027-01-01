# Point clouds from Matterport 360° panoramas: pipeline overview

*Status: 2026-12-24 · Pilot capture: villa T243 (Damac Lagoons, 65 panoramas, 2 storeys) · Repo: `ci-damac-pano-to-pc`*

## 1. Goal and constraints

- **Goal:** a metric 3D model of a villa from the 360° panoramas of a Matterport capture, with a consistent mapping
  between panoramas and 3D. It is the base for snag detection with an **optimal view**: every part of the surface is
  assigned the one camera and cube face best placed to inspect it, so each region is analysed once.
- **No paid Matterport exports** (MatterPak / E57): depth is estimated from the images.
- **Inputs:** panorama images, Matterport camera poses, floor heights, floor / room labels.
- **Independence rule:** Matterport's own 3D (raycasts on its mesh) and its skybox faces are used **only for
  evaluation or visual comparison**. A check in `tools/run_pipeline.sh` refuses pipeline code that refers to them.

## 2. Pipeline (current state: run G)

| Stage | What | How |
|---|---|---|
| 1. Matching | Same points in neighbouring panoramas | SuperPoint + LightGlue on 12 perspective crops per pano; low-contrast keypoints removed; matches checked against the known poses |
| 2. Anchors | Sparse metric 3D points | Triangulation with the Matterport poses; views through window glass set aside |
| 3. Depth | Dense metric depth per pano | MoGe-1 relative depth, scaled to the anchors, then corrected: local scale map, planes (floor, walls, doors, window panes), cross-view consensus |
| 4. Point cloud | Checked points | Each pixel checked against up to 8 neighbouring panos; 1 cm cloud |
| 5. Consistent surface | One mesh for the whole villa | All panos fused into one volume, weighted by closeness and viewing angle; the mesh is drawn back into every pano as its depth, so all panos agree on one surface |
| 6. Optimal view | Camera and cube face per surface part | 5 cm surface units, nearest camera that sees the unit, smoothing, shared 10 cm margin; per-face clean-up with superpixels |

Storeys share one frame through Matterport's poses.

## 3. How results are measured

- **Depth:** Matterport raycasts on 22 panoramas (evaluation only): error median and p90 by surface class and
  distance. Not scored: the view through window glass (raycasts pass through it), details under about 3 cm.
- **Keypoints:** truth check per match (where the reference point lands in the other panos).
- **Consistency:** disagreement between panos about the same surface point; thickness of a surface in the fused points.
- **Optimal view:** share of a camera's area in its largest connected patch, owned pieces per cube face, faces to
  process; face images and 360° images per camera.
- **Visual:** failure maps, slices, and a local 3D viewer (all runs, meshes, optimal-view variants).

## 4. Runs at a glance

Same evaluation for every run (22 panos, Matterport raycasts as reference):

| Run | Main idea | Depth error median / p90 | Floor / wall / ceiling / other | 4–8 m | Kept / rejected / unchecked | Cloud / mesh |
|---|---|---|---|---|---|---|
| A | Baseline: global scale per pano | 6.8 / 46.5 cm | 4.6 / 5.9 / 11.1 / 10.5 cm | 20.3 cm | 43 / 41 / 10 % | 6.4 M / 5.2 M |
| B | + floor and wall planes as hints in the scale fit | 5.4 / 31.0 cm | 2.9 / 4.6 / 8.5 / 11.0 | 18.8 | 48 / 34 / 13 | 7.1 M / 5.6 M |
| C | + cleaner keypoints, window-glass masking, planes override depth | 4.9 / 32.4 cm | 1.8 / 3.9 / 9.3 / 11.4 | 14.1 | 51 / 33 / 10 | 6.6 M / 5.4 M |
| D | + local scale map, cross-view consensus, villa box | **3.6 / 26.2 cm** | 1.5 / 2.9 / 6.6 / 9.6 | **8.1** | **78 / 11 / 9** | 9.0 M / 6.5 M |
| E | + depth-edge rule removed (completeness) | 4.1 / 30.5 cm | 1.7 / 3.2 / 7.2 / 11.0 | 11.2 | 75 / 16 / 6 | 10.2 M / 7.7 M |
| **E surface** | **+ one fused surface drawn into every pano** | **2.9 / 17.6 cm** ¹ | **1.2 / 2.6 / 5.5 / 5.2** ¹ | – | – | 9.5 M triangles |
| G | E's recipe with MoGe-1 depth (MIT; runs A–E used MoGe-2) | 4.0 / 25.7 cm | 1.7 / 3.3 / 6.2 / 9.7 | 10.3 | 72 / 20 / 5 | 9.7 M / 7.3 M |
| **G surface** | **one fused surface (current)** | **3.1 / 22.4 cm** ¹ | **1.5 / 2.8 / 5.5 / 5.5** ¹ | – | – | 9.6 M triangles |

¹ Glass panes left out; on the same pixels E's own depth gives 3.8 / 22.4 cm (1.6 / 3.2 / 7.0 / 8.3). E covers more
surface than D (raycast hits with depth: 83.8 → 95.5 %); its added pixels are less accurate (10.2 cm median), which
lowers the averages. On D's pixels E is unchanged (3.58 cm).

## 5. Evolution by technique

What each run does per technique (`=` unchanged from the previous run):

| Technique | A | B | C | D | E | E surface |
|---|---|---|---|---|---|---|
| Keypoints | SuperPoint + LightGlue, 2048 per crop | = | low-contrast removed, match confidence ≥ 0.5 | = | = | = |
| Window glass | – | – | through-glass views masked; panes as planes | = | = | = (pane conflicts visible) |
| Depth scaling | global model per pano (9 numbers) | + plane hints in the fit | = (cleaner anchors) | + local scale map from anchors | = | = |
| Planar approach | – | floor and walls as hints | planes override depth | planes refit on corrected depth, fixed in consensus | = | planes feed the fusion |
| Cross-view consistency | neighbour check only | = | = | + consensus with neighbours | = | one surface for all panos |
| Pixel validity | nadir, depth-edge rule, range | = | + glass mask | + villa box | − depth-edge rule | coverage from all panos |
| Fusion and mesh | per storey, kept pixels, equal weights | = | = | = | = | one volume, kept + unchecked, weighted, free space removes strays |
| Optimal view | – | – | – | v0 on per-pano depth | on E's depth | on the fused surface + superpixel clean-up |

### Planar approach: from hint to geometry

- **B, hint:** floor at camera height and flat walls enter the per-pano scale fit as virtual anchors. The scale is
  no longer guessed where anchors are missing (plain walls, far room ends). Floor 4.6 → 2.9 cm, walls 5.9 → 4.6 cm.
- **C, override:** after the scale fit, planes replace the depth where they agree with it: floor at camera height;
  walls, doors and cabinets (direction from the wall–floor line or anchors, position from agreeing anchors);
  window panes. Depth was tilted or warped inside flat surfaces. Floor 2.9 → 1.8 cm, walls 4.6 → 3.9 cm.
- **D, on corrected depth:** planes are refitted after the local scale map; plane pixels stay fixed in the consensus.
  Floor 1.5 cm, walls 2.9 cm.
- **E surface, through fusion:** plane depths enter the fused surface like any other depth. Floor 1.2 cm, walls 2.6 cm.
- **Still open:** planes are found per pano, so the same wall can sit at slightly different depths in different
  panos (offset between panos about 2.4 cm on walls); ceilings have no planes (5.5 cm). Tested and set aside: ceiling
  planes (parked), trusting plane points in the check (streaks at grazing angles).
- **Next:** villa-wide planes shared by all panos, used both to snap the fused mesh and as units for the optimal view.

### Depth scaling: from global to local

- **A:** one 9-number scale model per pano, fitted to the anchors. 6.8 cm.
- **B:** plane hints in the fit. 5.4 cm.
- **C:** cleaner keypoints raised anchors within 2 % of the reference from 55 to 64 % and halved wrong matches (9.8 →
  5.1 %), but depth alone barely moved (5.36 → 5.27 cm): outliers cancel out in the robust fit.
- **D:** a local scale correction map per pano from nearby anchors at similar depth. Half of the bad pixels were
  near anchors that the global model could not follow. 4.5 → 3.7 cm on its own.

### Cross-view consistency: from checking to agreeing

- **A–C:** each pixel is only checked against neighbouring panos; a third of all pixels was rejected, mostly correct
  surfaces at slightly different depths.
- **D:** consensus: each pano's depth moves to the median of its own and its neighbours' depth of the same surface.
  Rejected 33 → 11 %; points kept only thanks to the consensus are tagged approximate (4.0 cm median).
- **E surface:** one fused surface. Pixel → 3D goes through the pano's own ray onto the mesh, so a surface point has
  the same position in every pano by construction. Averaging several views also cancels part of each view's error:
  every surface class becomes more accurate than the panos' own depth (table above).
- **Remaining disagreement** between the panos' own depths and the fused surface, by area: 36 % under 3 cm, 25 %
  3–10 cm, 22 % over 10 cm (far walls and ceilings, frames, glass, objects), 17 % seen by one pano or none. Red does
  not mean the mesh is wrong there (it beats the own depth everywhere), but that the views cannot all be right.

### Pixel validity and completeness

- **A–D:** nadir (tripod) cut, a 3×3 depth-edge rule, range 0.2–8 m, sky; C adds the glass mask, D the villa box
  (removes neighbouring villas and the street: 0.5 % of points).
- **E:** the depth-edge rule also removed smooth surfaces seen at a grazing angle (dotted arcs on ceilings): 11.7 % of
  all pixels. Removed: coverage 83.8 → 95.5 %. It also brings back smeared depth at real edges (door frames), which
  the neighbour check and the fusion partly reject.
- **E surface:** the mesh covers 98.3 % of each pano's valid pixels and also fills the floor under the tripod from
  other views.

### Fusion and mesh

- **A–E:** TSDF mesh at 2 cm per storey, from pixels kept by the neighbour check, all with equal weight. Holes where
  pixels were rejected or unchecked; duplicate surfaces where storeys overlap (stairs).
- **E surface:** one volume for all panos; kept and unchecked pixels (rejected ones left out); weight per pixel =
  cos(viewing angle) / distance; a view that sees through a stray surface removes it. The mesh is drawn into every
  pano with a z-buffer (about one minute in total). Agreement with each pano's own depth: 1.7 cm median, 71 % within 5 cm.

### Optimal view: from scattered to compact

| Step | Change | Largest patch per camera ² | Regions | Faces to process |
|---|---|---|---|---|
| v0 (D) | score cos(angle) / distance × cube-face-edge factor | 33 % | 1,703 | 384 of 390 |
| distance only (D) | score 1 / distance, face chosen afterwards | 63 % | 1,502 | 383 |
| E | depth-edge rule removed | 72 % | 1,275 | 384 |
| E surface | all cameras on the fused surface | 90 % | 163 ³ | 367 |
| + superpixel clean-up | per face: majority owner per superpixel, islands and holes < 1 % removed | owned pieces per face 46 → 1 | – | 360 |

² Share of a camera's owned area in its largest connected patch. ³ After merging patches under 0.25 m² into the
neighbouring camera that sees them (529 before).

- **Why v0 was scattered:** cos(angle) / distance favours a camera standing farther back (rings around near
  cameras), and the face-edge factor tied ownership to cube-face seams. The noisy, layered surface (each pano's depth
  slightly different, 54 % of units made by one pano only) and the depth-edge holes added specks.
- **Distance metric:** Euclidean distance gives straight boundaries on flat surfaces. Resolution on the surface
  (distance / cos(angle)) is physically closer to inspection quality but gives curved boundaries; planned: Euclidean
  distance plus a gate that drops views more grazing than about 60–70°.
- **Outputs:** per pano and cube face the own-surface mask, own + margin mask and region map
  (`views*/faces/<pano>.npz`), 360° masks (`imgs/T243/E/views_surface_reg/equirect/masks/`), region list,
  faces to process.
- **Limit of the clean-up:** each face is cleaned on its own, so neighbouring cameras can disagree slightly at
  boundaries; window glass is still mixed.

## 6. Key lessons

- **Depth is single-view (MoGe per pano).** The big gains came from correcting it with geometry (planes) and with
  other views (scale map, consensus, fusion), not from more or better keypoints.
- **Agreeing beats checking.** Rejecting pixels that panos disagree on loses surface; making them agree (consensus,
  then one fused surface) keeps the surface and makes it more accurate.
- **Validity rules need measuring.** The depth-edge rule, meant for smeared depth at edges, removed 11.7 % of all
  pixels, mostly good ones.
- **The optimal view is only as clean as the geometry:** most of its specks came from inconsistent depth, not from
  the assignment.
- **Bugs found on the way:** the segmentation's window class was never mapped; the neighbour check rejected correct
  plane points when a neighbour's depth was wrong.
- **Tested and dropped:** keypoint score cut-off, blur against JPEG blocks, match confidence ≥ 0.6, an
  edge-along-epipolar filter, a patch filter for repeating patterns, growing the glass mask by depth, two knobs of the
  scale map (shrink, cap), the cos(angle) / distance score and the cube-face-edge factor for the optimal view.

## 7. Priorities: limitations and next steps

| Priority | Area | Limitation | Next step |
|---|---|---|---|
| **Now** | Optimal view | Per-face clean-up is not consistent across cameras; holes in planes | Plane-based assignment: villa-wide planes cut into 1–2 m tiles, one camera per tile, pixels mapped by their own ray onto the plane; superpixels only for non-flat parts; incidence gate |
| High | Geometry | Planes per pano only; ceilings 5.5 cm; 22 % of the surface with views > 10 cm apart | Villa-wide planes; snap the fused mesh to them; ceiling planes |
| High | Window glass | Panes placed up to ~30 cm apart by different panos (window recess) | Shared pane planes across panos |
| Medium | Non-planar surfaces ("other") | 5.2 cm median, p90 ~0.9 m (edges, thin structures) | Needed for precise snag back-mapping: breakdown by type, MVS for textured regions |
| Low | Keypoints, poses | Saturated for depth; ~1.5 % gross 3+ view outliers; ~1.5 cm pose offsets | Only if needed |
| Parked | Scale model; licences; validation | sh2 extrapolates badly (#49); SuperPoint non-commercial; one villa only | Regularised scale model; permissive keypoint model; second villa |

## 8. Where to find things

- **Plan, findings and backlog:** `plan.md`; optimal view: `docs/optimal_view_pipeline.md`; implementation
  details: `docs/pipeline_reference.md`.
- **Runs:** `outputs/T243` (A), `outputs/T243_B`, `outputs/T243_Cg` (C), `outputs/T243_D`, `outputs/T243_E`
  (`surface/`: fused mesh and per-pano surface depth; `views_surface_reg/`: optimal view). Per-run record with changes,
  commands and results in `runs/<A|B|C|D|E>/RUN.json`.
- **Code:** `scripts/p1_*`, `scripts/p2_*` (sparse, glass, scale, refine, planes, dense), `scripts/p3_surface.py`
  (consistent surface), `scripts/p3_views.py` (optimal view), `panopc/` (shared modules); evaluation and pictures in
  `tools/`.
- **Viewer:** `python tools/build_viewer.py data/T243_9Mjc534HGfP runs/A/raycast runs/seg/T243 viewer/data/T243`
  (or `--views-only` for the optimal-view layers), then `bash tools/serve_viewer.sh` (local only).
