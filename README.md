# ci-damac-pano-to-pc

Metric 3D models of villas from Matterport 360° panoramas (no paid 3D exports), and an **optimal view** on top:
every part of the surface is assigned to the one camera that sees it best, for snag detection.

Pilot: villa T243 (Damac Lagoons, 65 panoramas, 2 storeys). Fused surface accurate to about 3 cm (median).

## Start here
- `docs/pipeline_overview.md`: panoramas → 3D, current state, results, challenges
- `docs/optimal_view_pipeline.md`: optimal view per camera, coverage, resolution (GSD)
- `docs/pipeline_reference.md`: scripts, parameters, files
- `plan.md`: findings and backlog

## Layout
- `scripts/`: pipeline steps (`p1_*` matching, `p2_*` anchors / depth / corrections / point cloud, `p3_*` fusion and optimal view)
- `panopc/`: shared modules (capture, sphere geometry, depth, rasteriser, mesh visibility, crops)
- `tools/`: evaluation, pictures, viewer build
- `viewer/`: local 3D viewer (data built by `tools/build_viewer.py`)
- `docs/pages/`: explainer pages

Not in the repo: captures (`data/`), run outputs (`outputs/`, `runs/`), pictures (`imgs/`), third-party code
(`third_party/`, e.g. MoGe), and credentials (`.env`: Matterport API / SDK keys).
