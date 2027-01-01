#!/usr/bin/env python3
"""Export Matterport panoramas + poses through the Model API (GraphQL), no browser needed.

Credentials: MATTERPORT_API_KEY and MATTERPORT_API_SECRET (API token id + secret) in .env.

Usage:
    set -a; . ./.env; set +a
    .venv/bin/python export_modelapi.py <model_id> [<model_id> ...] --out data [--resolution 2k] [--equirect 8192]
    .venv/bin/python export_modelapi.py --list          # list models visible to the token

Output per model (data/<model_id>/):
    model.json          name, description, floors, rooms, export info
    panos.json          one record per scan location: ids, floor, room, neighbours,
                        location position (floor point), pano position (camera), rotation quaternion
                        (Model API frame, z up), skybox file names
    panos.csv           same, flat
    skybox/<location_id>/skybox0..5.jpg   cube faces: 0 up, 1-4 sides clockwise, 5 down
    equirect/<location_id>.jpg            stitched panorama (only with --equirect)

Re-running skips files that already exist, so an interrupted export can be resumed.
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://api.matterport.com/api/models/graph"

LIST_QUERY = '{ models(query:"*", pageSize:1000) { results { id name created } } }'

MODEL_QUERY = """query($id: ID!, $res: String!) {
  model(id: $id) {
    id name description created modified
    floors { id sequence label }
    rooms { id label floor { id } }
    locations {
      id neighbors
      position { x y z }
      floor { id sequence label }
      room { id label }
      pano {
        id placement label resolutions
        position { x y z }
        rotation { x y z w }
        skybox(resolution: $res) { status format children }
      }
    }
  }
}"""


def gql(session, query, variables=None):
    for attempt in range(5):
        r = session.post(API, json={"query": query, "variables": variables or {}}, timeout=120)
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        data = r.json()
        if data.get("errors"):
            raise RuntimeError(json.dumps(data["errors"])[:1000])
        return data["data"]
    r.raise_for_status()


def face_urls(pano):
    """The 6 skybox URLs ordered skybox0..5, or None if not available."""
    sb = pano.get("skybox") or {}
    urls = sb.get("children") or []
    if sb.get("status") != "available" or len(urls) != 6:
        return None
    return sorted(urls, key=lambda u: int(u.split("_skybox")[1].split(".")[0]))


def download(url, path):
    tmp = path.with_suffix(".part")
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 200 and r.content[:2] == b"\xff\xd8":
                tmp.write_bytes(r.content)
                tmp.rename(path)
                return True
            if r.status_code in (401, 403):  # signed URL expired: caller refetches
                return False
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    return False


def write_csv(records, path):
    fields = ["location_id", "pano_id", "floor_seq", "floor_label", "room_label", "placement",
              "cam_x", "cam_y", "cam_z", "qx", "qy", "qz", "qw", "loc_x", "loc_y", "loc_z", "neighbors"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            p, q, lp = r["pano_position"] or {}, r["rotation"] or {}, r["location_position"] or {}
            w.writerow({
                "location_id": r["location_id"], "pano_id": r["pano_id"],
                "floor_seq": r["floor_sequence"], "floor_label": r["floor_label"], "room_label": r["room_label"],
                "placement": r["placement"],
                "cam_x": p.get("x"), "cam_y": p.get("y"), "cam_z": p.get("z"),
                "qx": q.get("x"), "qy": q.get("y"), "qz": q.get("z"), "qw": q.get("w"),
                "loc_x": lp.get("x"), "loc_y": lp.get("y"), "loc_z": lp.get("z"),
                "neighbors": " ".join(r["neighbors"]),
            })


def export_model(session, model_id, out_root, resolution, equirect_width, workers):
    out = out_root / model_id
    m = gql(session, MODEL_QUERY, {"id": model_id, "res": resolution})["model"]
    if m is None:
        raise RuntimeError(f"model {model_id} not found or not accessible")
    locs = m["locations"]
    print(f"{model_id} {m['name'].strip()}: {len(locs)} locations, {len(m['floors'])} floors")

    records, jobs, missing = [], [], []
    for loc in locs:
        pano = loc.get("pano") or {}
        urls = face_urls(pano) if pano else None
        if urls is None:
            missing.append((loc["id"], (pano.get("skybox") or {}).get("status")))
        floor, room = loc.get("floor") or {}, loc.get("room") or {}
        records.append({
            "location_id": loc["id"], "pano_id": pano.get("id"),
            "floor_id": floor.get("id"), "floor_sequence": floor.get("sequence"), "floor_label": floor.get("label"),
            "room_id": room.get("id"), "room_label": room.get("label"),
            "neighbors": loc.get("neighbors") or [],
            "location_position": loc.get("position"),
            "pano_position": pano.get("position"), "rotation": pano.get("rotation"),
            "placement": pano.get("placement"), "pano_label": pano.get("label"),
            "resolutions": pano.get("resolutions"),
            "skybox": [f"skybox/{loc['id']}/skybox{i}.jpg" for i in range(6)] if urls else None,
        })
        if urls:
            d = out / "skybox" / loc["id"]
            d.mkdir(parents=True, exist_ok=True)
            jobs += [(loc["id"], i, u, d / f"skybox{i}.jpg") for i, u in enumerate(urls)]

    out.mkdir(parents=True, exist_ok=True)
    info = {k: m[k] for k in ("id", "name", "description", "created", "modified", "floors", "rooms")}
    info["export"] = {"source": "Matterport Model API", "resolution": resolution,
                      "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "frame": "Model API, z up, metres", "face_order": "skybox0 up, 1-4 sides clockwise, 5 down",
                      "locations_without_skybox": missing}
    (out / "model.json").write_text(json.dumps(info, indent=2))
    (out / "panos.json").write_text(json.dumps(records, indent=2))
    write_csv(records, out / "panos.csv")
    if missing:
        print(f"  {len(missing)} locations without a {resolution} skybox: {missing[:5]}")

    # Download faces; refetch signed URLs once if some expired
    for round_ in range(2):
        todo = [j for j in jobs if not j[3].exists()]
        if not todo:
            break
        t0 = time.time()
        with ThreadPoolExecutor(workers) as ex:
            ok = list(ex.map(lambda j: download(j[2], j[3]), todo))
        print(f"  downloaded {sum(ok)}/{len(todo)} faces in {time.time() - t0:.0f}s")
        if all(ok):
            break
        fresh = {l["id"]: face_urls(l["pano"]) for l in
                 gql(session, MODEL_QUERY, {"id": model_id, "res": resolution})["model"]["locations"] if l.get("pano")}
        jobs = [(lid, i, fresh[lid][i], p) for lid, i, _, p in jobs if fresh.get(lid)]
    failed = [str(j[3]) for j in jobs if not j[3].exists()]
    if failed:
        print(f"  FAILED faces: {len(failed)} (re-run to retry), e.g. {failed[:3]}")

    if equirect_width:
        import cv2
        from stitch_skybox import equirect_maps, stitch  # noqa: F401
        eq_dir = out / "equirect"
        eq_dir.mkdir(exist_ok=True)
        done = 0
        t0 = time.time()
        for r in records:
            dst = eq_dir / f"{r['location_id']}.jpg"
            if not r["skybox"] or dst.exists():
                continue
            faces = [cv2.imread(str(out / f)) for f in r["skybox"]]
            if any(f is None for f in faces):
                continue
            cv2.imwrite(str(dst), stitch(faces, equirect_width), [cv2.IMWRITE_JPEG_QUALITY, 95])
            done += 1
        print(f"  stitched {done} panoramas ({equirect_width}x{equirect_width // 2}) in {time.time() - t0:.0f}s")
    return len(failed) == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_ids", nargs="*")
    ap.add_argument("--out", default="data", type=Path)
    ap.add_argument("--resolution", default="2k", help="skybox resolution: 2k (2048 px faces), high (1024), low")
    ap.add_argument("--equirect", type=int, default=0, metavar="WIDTH",
                    help="also stitch equirect panoramas of this width (8192 keeps full 2k detail)")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads")
    ap.add_argument("--list", action="store_true", help="list models visible to the token and exit")
    args = ap.parse_args()

    key, secret = os.environ.get("MATTERPORT_API_KEY"), os.environ.get("MATTERPORT_API_SECRET")
    if not (key and secret):
        sys.exit("Set MATTERPORT_API_KEY and MATTERPORT_API_SECRET (source .env)")
    session = requests.Session()
    session.auth = (key, secret)

    if args.list:
        for m in sorted(gql(session, LIST_QUERY)["models"]["results"], key=lambda m: m["name"]):
            print(m["id"], m["created"][:10], m["name"].strip())
        return
    if not args.model_ids:
        ap.error("give at least one model id (or --list)")
    ok = all([export_model(session, mid, args.out, args.resolution, args.equirect, args.workers)
              for mid in args.model_ids])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
