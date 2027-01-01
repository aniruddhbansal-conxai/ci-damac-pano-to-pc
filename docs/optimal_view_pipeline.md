# Optimal view for snag detection: pipeline overview

*Status: 2026-12-31 · Capture: villa T243 (65 panoramas, 2 storeys) · Current: optimal view v1 on run G (MoGe-1
depth, fused surface) · Repo: `ci-damac-pano-to-pc` · Reconstruction pipeline: `docs/pipeline_overview.md`*

## 1. Goal and constraints

- **Goal:** every part of the villa's surface is analysed for snags **once**, in the camera that sees it best. Per
  camera the output is the region it owns, the crops (views) that snag detection runs on, and a resolution figure per
  region; a coverage check shows that no surface is left out.
- **Input:** a reconstruction run (fused surface mesh, per-pano depth, glass masks, segmentation, poses).
- **Independence rule:** Matterport's raycasts are used **only to evaluate** coverage, never to build the result.
- **Two-sided surfaces:** a surface seen from two sides (interior walls, doors) is viewed from both. Of the outer
  walls, only the two short facades (entrance, garage) need their outer face; the long side walls are party walls
  next to the neighbouring villas and need no view.
- **Naming:** `<reconstruction run>.v<n>`, e.g. **G.v1** = optimal view v1 on run G. Folders: v0 = `views_surface_reg/`
  (older: `views/`, `views_surface/`), v1 = `views_v1/`, later versions `views_v<n>/`.

## 2. Pipeline (current state: v1)

| Step | What | How |
|---|---|---|
| 1. Surface units (v0) | 5 cm voxels of the surface | Every pano's surface depth (the fused mesh drawn into the pano), every 3rd pixel, voxelised; per voxel mean position, normal and majority segmentation class |
| 2. Visibility (v0) | Which cameras see a voxel | The voxel's distance matches the camera's surface depth at its pixel within 5 cm (or 5 %), up to 8 m |
| 3. Owner (v0) | One camera per voxel | Nearest camera that sees it; smoothing (ICM): changing to a neighbour's camera is preferred when it saves a disagreement penalty (0.15 per neighbour on a smooth surface, 0.03 across edges); regions under 0.25 m² go to the neighbouring camera that sees them |
| 4. Margin (v0) | Shared band | A camera also gets the voxels within 10 cm of its region that it sees, so a snag on a boundary is fully inside one view |
| 5. Masks (v0) | Owned pixels per camera | Per cube face (512 px): voxel behind each pixel → owner; clean-up per face with superpixels (majority owner per superpixel, islands and holes under 1 % of the face removed); 360° masks |
| 6. Resolution (v1) | GSD per region | mm of surface per pano pixel (section 3), median and worst 10 % per region; cameras within 2× the owner's GSD; backup camera |
| 7. Coverage (v1) | Is every surface viewed? | Status of every mesh triangle (owned, margin only, seen but lost, blind, party wall, artefact); evaluation against Matterport's raycasts |
| 8. Audit (v1) | Where v0's masks are wrong | Per camera: own pixels on the tripod, through glass, on surface a clearly nearer camera sees, or with no surface behind |
| 9. Crops (v1) | Views for snag detection | Per camera, perspective crops that together cover all own + margin pixels, with exact yaw, pitch, horizontal and vertical FOV; a crop may contain other cameras' pixels, only own pixels count for detections |

## 3. How results are measured

- **Resolution (GSD):** one pixel of the 4096-px pano spans 0.088°; on a surface at distance d seen at angle θ from
  head-on it covers d × 0.088° / cos θ (3 m head-on: 4.6 mm; 3 m at 60°: 9.2 mm). Smaller = finer detail for snag
  detection. Per region the worst 10 % is the confidence figure; no thresholds (the detector's needs decide).
- **Mesh visibility** (coverage, audit; `panopc/meshvis.py`): the fused mesh (decimated to 1 M triangles) is drawn
  into every pano. A camera sees a triangle where it is the first hit, or where the triangle's centre agrees with the
  mesh's depth within max(3 cm, 2 pixel footprints) (the fused surface has folds a few cm deep that hide valley
  triangles). Pixels through window glass, the tripod area and window pixels whose surface is not the pane do not
  count; a triangle also counts as seen when most of its neighbours are.
- **Coverage on the mesh (pipeline only):** each triangle once, by area: *covered* (inside the own mask of a camera
  that sees it), *margin only*, *seen but lost* (a camera sees it, no mask has it), *blind* (no camera sees it),
  *party wall* (blind outer face of the long side walls), *artefact* (mesh piece under 0.25 m²).
- **Coverage against Matterport (evaluation only):** the raycast hits of 22 panos are samples of the true surface.
  Each hit is followed along its own ray into our mesh and takes the status of the triangle there, or *mesh hole* if
  our mesh has no surface in that direction (depth errors of our mesh do not count as gaps).
- **Audit flags** (per camera, own pixels, area on the surface): *tripod* (below −65°, the image shows the tripod);
  *through glass*; *nearer camera* (a camera at least 20 % nearer sees that surface within 70° of head-on, i.e.
  v0's own rule broken; areas of at least 0.05 m²); *no surface* (no mesh behind the pixel); *finer view* (another
  camera at least 2× finer; information only, the rule picks the nearest camera by design).
- **Compactness:** share of a camera's owned area in its largest connected patch; owned pieces per cube face.

## 4. Versions at a glance

| Version | Change | Largest patch per camera | Regions | Faces to process |
|---|---|---|---|---|
| first test (run D) | score cos(angle) / distance × cube-face-edge factor | 33 % | 1,703 | 384 of 390 |
| distance only (D) | score 1 / distance, face chosen afterwards | 63 % | 1,502 | 383 |
| run E | depth-edge rule removed in the reconstruction | 72 % | 1,275 | 384 |
| E surface | all cameras on the fused surface | 90 % | 163 | 367 |
| **v0** (E, G) | + superpixel clean-up per face | owned pieces per face 46 → 1 | 184 (G) | 359 (G) |
| **v1** (G) | v0 + resolution, coverage, audit, crops | unchanged (v0's ownership) | 184 | – (crops instead) |

- **Why the first test was scattered:** cos(angle) / distance favours a camera standing farther back (rings around
  near cameras); the face-edge factor tied ownership to cube-face seams; each pano's slightly different depth made a
  layered surface. Using one fused surface for all cameras made regions compact.

## 5. Results: G.v1

**Coverage on the mesh** (1,242 m²): covered 85.5 %, margin only 2.5 %, seen but lost 7.5 %, blind 2.0 %, party wall
0.25 %, artefact 2.3 %. Most lost area: Patio, Dining / Living Room, Garage (about 10 m² each). 22 % of the area is
claimed by more than one camera (upper bound; partly the tolerance of the visibility test).

**Coverage against Matterport** (2.6 M raycast hits):

| | All | Floor | Wall | Ceiling | Other |
|---|---|---|---|---|---|
| Covered | 89.5 % | 78.9 % | 94.4 % | 88.3 % | 82.9 % |
| Margin only | 1.8 % | 3.7 % | 1.2 % | 1.5 % | 2.4 % |
| Seen but lost | 3.5 % | 12.5 % | 1.5 % | 1.4 % | 4.2 % |
| Mesh hole | 4.2 % | 4.2 % | 2.3 % | 7.1 % | 8.3 % |

Floors lose most around each camera: v0 gives the floor under a camera to that camera, whose image shows the tripod.
Lowest coverage: #62 Garage (25 % mesh holes), #24 Patio, #55 Balcony 2.

**Resolution:** covered area median 3.9 mm/px, worst 10 % above 10 mm/px. Per region the worst-10 % GSD is
12.4 mm/px for the median region; the coarsest tenth of regions are above 68 mm/px (far or grazing views); 55 of 184
regions have no second camera within 2× the owner's GSD.

**Audit of v0's masks** (1,134 m² owned): tripod 77 m² (6.8 %), through glass 19 m² (1.7 %), nearer camera 84 m²
(7.4 %); finer view (information) 120 m².

**Crops:** 498 (median 8 per camera), median FOV 83° × 88°, all own pixels inside a crop; 55 % of the crops are also
plain longitude / latitude boxes on the 360° image (the others are floor / ceiling or wide pieces: perspective).

## 6. Known errors and their causes

| Error seen in the masks | Example | Cause | Stage | In v1 |
|---|---|---|---|---|
| Stray patches owned by another camera | #4 louvre blob, #5 louvre hole | Visibility test with 5 cm tolerance fails on thin / see-through parts (louvres, frames, door leaves) | optimal view | flagged (nearer camera) |
| Window pieces, views through glass | #50 wall owned by #55 on the balcony | Glass mask misses a pane; the camera outside is closer | glass mask → optimal view | flagged (through glass) |
| Holes in a camera's own area | #50 left wall, #50 ceiling | Holes in the fused mesh (already before decimation) | fusion | reported (no surface, mesh hole) |
| Pixels flipped by the clean-up | #26 kitchen-island blob | Superpixel majority and neighbour-voxel lookup per face | optimal view | visible in coverage |
| Ragged boundaries, different per camera; objects cut | corridor doors (#2); #4 wall end at 63° | Nearest-camera rule without incidence gate; clean-up per face | optimal view | unchanged; margin keeps boundary snags in one view |
| Floor under the camera owned by it | every camera | The tripod area is not excluded from v0's visibility | optimal view | flagged (tripod) |
| Irregular shapes: concave, holes, > 180° wide | #0, #2, #5, #6 | Ownership follows the surface, not the image | – | handled by crops |

## 7. Key lessons

- **The optimal view is only as clean as the geometry.** Most specks came from inconsistent depth; one fused surface
  for all cameras made regions compact.
- **Exact visibility on the fused mesh is too strict today.** Deciding ownership per mesh triangle (tested for v2)
  fragmented it: per-triangle normals are noisy (neighbours differ by 27°), small triangles own no pixel, and the
  surface has folds a few cm deep. Smoothing normals and a small depth tolerance cut the disagreement between
  neighbouring triangles from 34 % to 11 %, still too fragmented.
- **Thin structures collapse in fusion.** Walls, doors and glass thinner than the fusion band (±10 cm) merge into one
  sheet or a wrinkled double: 36 % of wall area, 56 % of doors and 67 % of windows are seen from both sides.
- **Measure the deliverable.** The audit and coverage work on the masks and crops that snag detection uses, not on
  intermediate units.

## 8. Next steps

| Priority | Item | Idea |
|---|---|---|
| **Now** | Debug unmapped pixels | Per camera, why pano pixels have no owned surface: sky / outdoor, beyond 8 m, through glass, tripod, mesh hole (pixel rejected upstream, no other view) |
| **Now** | Simpler camera regions (v2 design) | 1–2 longitude / latitude boxes per camera chosen directly (cover the surface with few boxes; a part may go to the 2nd / 3rd best camera; small overlaps allowed) instead of deriving regions from voxels |
| High | Tripod floor | Exclude the tripod area from each camera's visibility, so the floor goes to a camera that sees it |
| High | Side-aware fusion (reconstruction run H) | Each view only updates the side of the surface it looks at: thin walls keep both faces, folds disappear |
| Medium | Viewer layers | Coverage status, GSD, audit flags and crops in the local viewer |

## 9. Where to find things

- **Code:** `scripts/p3_views.py` (v0), `scripts/p3_views_v1.py` (v1), `scripts/p3_regions.py` (mesh-triangle
  ownership, parked), `panopc/meshvis.py` (mesh visibility), `panopc/crops.py` (crops), `panopc/raster.py` (mesh
  drawn into a pano), `tools/coverage_eval.py` (evaluation against Matterport), `tools/views_equirect.py`
  (360° masks).
- **Outputs (G.v1):** `outputs/T243_G/views_v1/` (`regions_gsd.csv`, `crops.csv`, `per_camera.csv`, `coverage.json`,
  `tri_status.npz`, `summary.json`); evaluation `runs/G/metrics/coverage_v1.json`; pictures
  `imgs/T243/G/views_v1/equirect/<camera>.jpg` (own area bright, margin yellow, crops green, tripod blue, through
  glass red, nearer camera orange, no surface purple).
- **v0:** `outputs/T243_G/views_surface_reg/` (`voxels.npz`, `regions.csv`, `faces/`), 360° masks
  `imgs/T243/G/views_surface_reg/equirect/masks/` (own = 255, margin = 128), plans by owner
  `imgs/T243/G/views_surface_reg/owners_storey<k>.png`.
- **Commands (G.v1):**
  `python scripts/p3_views_v1.py data/T243_9Mjc534HGfP outputs/T243_G outputs/T243_G/views_surface_reg imgs/T243/G/views_surface_reg/equirect/masks runs/seg/T243_v2 imgs/T243/G/views_v1`,
  then `python tools/coverage_eval.py data/T243_9Mjc534HGfP runs/A/raycast runs/seg/T243 outputs/T243_G runs/G/metrics/coverage_v1.json`.
