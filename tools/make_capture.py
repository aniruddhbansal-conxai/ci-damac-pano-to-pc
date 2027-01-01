"""Build a pipeline capture folder (panos.json + capture_meta.json + equirect/) from the SDK render
export (extract_pano_from_matterport.py) and the Model API export (export_modelapi.py).

Same format as the original data/README.md (lens-qaqc-plumbline-runner copy):
  panos.json         SDK positions (y up), Model API quaternion (z up), floor/room, neighbours
  capture_meta.json  Model API position + rotation per pano (used by load_capture to cross-check)

usage: python tools/make_capture.py <sdk dir> <api dir> <out dir> <capture name>
"""
import json
import shutil
import sys
from pathlib import Path


def main(sdk_dir, api_dir, out_dir, name):
    sdk_dir, api_dir, out = Path(sdk_dir), Path(api_dir), Path(out_dir)
    sweeps = {s["id"]: s for s in json.loads((sdk_dir / "sweeps.json").read_text())}
    api = {r["location_id"]: r for r in json.loads((api_dir / "panos.json").read_text())}
    (out / "equirect").mkdir(parents=True, exist_ok=True)
    panos, meta, missing = [], {}, []
    for sid, s in sweeps.items():
        a = api.get(sid)
        img = sdk_dir / "equirect" / f"{sid}.jpg"
        if a is None or not img.exists():
            missing.append(sid)
            continue
        shutil.copy2(img, out / "equirect" / img.name)
        floor, room = s.get("floorInfo") or {}, s.get("roomInfo") or {}
        panos.append({
            "sweep_id": sid,
            "capture_index": int(a["pano_label"]) if str(a.get("pano_label", "")).isdigit() else None,
            "image": f"equirect/{sid}.jpg",
            "position": s["position"], "puck_position": s.get("puckPosition"),
            "rotation_euler_deg": s.get("rotation"), "rotation_quaternion": a["rotation"],
            "floor_id": floor.get("id"), "floor_sequence": floor.get("sequence"), "floor_name": a.get("floor_label"),
            "room_id": room.get("id"), "room_label": a.get("room_label") or "UNLABELLED", "room_tags": [],
            "neighbors": s.get("neighbors") or [], "enabled": s.get("enabled", True),
            "alignment_type": s.get("alignmentType"), "placement_type": s.get("placementType"),
        })
        meta[sid] = {"position": a["pano_position"], "rotation": a["rotation"]}
    panos.sort(key=lambda p: (p["capture_index"] is None, p["capture_index"]))
    (out / "panos.json").write_text(json.dumps({"capture": name, "panos": panos}, indent=1))
    (out / "capture_meta.json").write_text(json.dumps({"panos": meta}, indent=1))
    for f in ("model.json", "sweeps.json", "verify.json"):
        if (sdk_dir / f).exists():
            shutil.copy2(sdk_dir / f, out / f)
    print(f"{name}: {len(panos)} panos written to {out}; missing {len(missing)}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
