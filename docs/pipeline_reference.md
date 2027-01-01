# Pipeline reference: panoramas → point cloud (implementation details)

Companion to [`plan.md`](../plan.md): scripts, parameters, files. Values are
the code defaults as of 2026-12-17 (past_overall_plan.md baseline).

## Environment and run
- Conda env `pano-pc` (Python 3.10): torch 2.14 + CUDA 12.6, **open3d 0.19.0** (pinned: in 0.20
  `ScalableTSDFVolume` returns an empty mesh, even for a synthetic wall), opencv, scipy, LightGlue
  (git), utils3d (pinned commit), MoGe from `third_party/MoGe` (editable, no deps).
- `.venv`: exporters only (requests, playwright).
- Full run: `bash tools/run_pipeline.sh <capture dir> <out dir>`; `START=<step>` resumes,
  `GPU=<n>` picks the GPU, `PANOPC_DEPTH_MODEL=<repo>` picks the depth model. Logs:
  `<out>/logs/<step>.log`. Run detached (`nohup`).

## Data preparation
| Tool | Does | Output |
|---|---|---|
| `export_modelapi.py <model>` | Model API: poses, floors, rooms, 2k cube faces (optional stitched equirect) | `data/api/<model>/` |
| `extract_pano_from_matterport.py <model>` | SDK: 4096×2048 equirect renders facing a fixed world heading, sweep records | `data/sdk/<model>/` |
| `tools/verify_sdk_images.py <sdk> <api>` | Each SDK image vs its stitched cube faces (correlation over all headings): correct ≥ 0.82, wrong ≤ 0.28 on T243; threshold 0.6 | `verify.json` |
| `tools/make_capture.py <sdk> <api> <out> <name>` | Pipeline format: `panos.json` (SDK positions, y up; Model API quaternion, z up), `capture_meta.json`, `equirect/` | `data/<name>_<model>/` |

World frame: Model API, z up, metres. SDK → world: `(x, y, z) = (sdk.x, −sdk.z, sdk.y)`.

## Stage 1: keypoints and matching
- `scripts/p1_match.py`, `panopc/features.py`: each pano → 12 perspective views (8 at the horizon, 4
  at 45° down), 90° FOV, 1024 px. SuperPoint (max 2048 keypoints per view) + LightGlue between view
  pairs whose yaw differs ≤ 90°. Nadir below −65° masked (tripod). Matches stored in equirect pixels.
- `scripts/p1_calibrate.py`: metadata-free spherical 8-point RANSAC per pair (removes wrong matches);
  pixel-to-ray model compared and tuned: mirrored (`lon_sign −1`), pano tilt from the quaternion,
  `lon0`, `lat0`; per-pano extra rotation fitted as a pose-consistency measure.
- `scripts/p1_checks.py`: A old vs new model overlays; B three-pano transfer; C triangulated floor vs
  Matterport floor point (±25 cm window, densest 2 cm band).
- Outputs: `<out>/phase1/matches.npz`, `verified.npz`, `calibration.json`, overlays, `checks/`.

## Stage 2: triangulation
- `scripts/p2_sparse.py`: pairs = walk-graph neighbours + same-floor panos within 4.5 m. Matches kept
  if epipolar error < 3 px with the known poses, both depths in front and < 25 m. Tracks = connected
  keypoints; each triangulated from all its rays (poses fixed); observations > 3 px dropped (3
  rounds); points need ≥ 2 panos and minimum parallax.
- Outputs: `<out>/phase2/sparse.npz` (points, observations), `sparse.ply`, `sparse.json` (statistics).

## Stage 3: depth
- `scripts/p2_depth.py`, `panopc/depth.py`: MoGe panorama mode: 12 views (icosahedron vertices, 90°
  FOV, 512 px) → per-view depth → merged by log-depth-gradient least squares into a 1920×960 distance
  map (arbitrary global scale). `--batch 10` ≈ 15 GB GPU. Model via `PANOPC_DEPTH_MODEL` (default
  MoGe-1 `Ruicheng/moge-vitl`).
- `scripts/p2_scale.py`: per pano, fit log(true / predicted distance) at anchor observations
  (skipping depth edges, 5×5 max/min ratio > 1.04; ≥ 40 observations): `scale` (1 parameter),
  `affine` (2), `sh2` (9, spherical harmonics of the ray direction). Fit on even anchor ids, test on
  odd; final fit on all. Floor check with `sh2`.
- Outputs: `<out>/phase2/depth/<sweep>.npz` (`dist` float16, `mask`), `depth_scale.json`.

## Stage 4: 3D model
- `scripts/p2_dense.py`: metric depth = MoGe distance × the pano's best held-out scale model. Dropped:
  depth edges (3×3 ratio > 1.04), nadir below −65°, < 0.2 m, > 8 m. Neighbour check on a stride-2
  grid, up to 8 panos within 6 m (and 2 m height): agree = depth within max(5%, 3 cm), capped by
  `--max-tol` (baseline 0.10 m); counts only if rays differ ≥ `--min-angle` (baseline 5°);
  contradict = neighbour sees through. Kept: agree ≥ 1 and agree > contradict; unchecked →
  `dense_unverified.ply`. Fusion: 1 cm voxels per floor; TSDF 2 cm voxels, 10 cm truncation, 6 cube
  faces of 512 px per pano, fragments < 500 triangles removed.
- Variant `dense_t06`: `--max-tol 0.06`, no mesh.
- `scripts/p2_sharpness.py`: wall thickness (PCA std along the normal, 25 cm radius, band 0.3–2.0 m
  above storey level) and coverage vs a reference cloud.
- `scripts/p2_render.py`: dollhouse and top-down renders (Open3D headless).
- Outputs: `<out>/phase2/dense/` (`dense.ply`, `dense_floor<k>.ply`, `mesh*.ply`, slices, `dense.json`),
  `render/`.

## Output folders (T243)
| Folder | Contents |
|---|---|
| `outputs/T243/` | run A; its `phase1/` is shared by all runs |
| `outputs/T243_<B–E>/` | runs B–E |
| `outputs/T243_moge1/` | MoGe-1 depth maps (`phase2/depth/`), the input of run G |
| `outputs/T243_G/` | run G, current: E's recipe with MoGe-1 depth; fused surface, optimal view |

## Viewers and figures
- `tools/viz_stages.py <capture> <out> imgs/<capture> a-b ...`: stage-by-stage figures for pano pairs
  (matches, triangulation, depth vs Matterport raycasts, meshes) + `depth_vs_raycast.json`.
- `tools/sample_raycasts.py <model> <out>/raycast <sweep> ...`: Matterport viewer-mesh hits around
  panos (Showcase SDK, **evaluation only**), about 130k per pano in about 20 s.
- `tools/build_viewer.py` packs anchors, observations, clouds (3 cm), meshes (400k triangles),
  raycasts and pano thumbnails into `viewer/data/<capture>/`; `tools/serve_viewer.sh` serves
  `viewer/index.html` (three.js r170, vendored, MIT) on a free local port.
