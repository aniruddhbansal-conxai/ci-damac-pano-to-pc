#!/usr/bin/env python3
"""Export Matterport 360 panoramas + sweep poses through the Showcase SDK (headless Chromium).

Works with private models: the SDK key (MATTERPORT_SDK in .env) is what grants access.

Usage:
    set -a; . ./.env; set +a
    .venv/bin/python sdk_export.py <model_id> --out data [--width 4096] [--limit 2]

Output:
    data/<model_id>/model.json        model details
    data/<model_id>/sweeps.json       all sweeps: id, position, rotation, floor, room, neighbors
    data/<model_id>/sweeps.csv        same, flat
    data/<model_id>/equirect/<sweep_id>.jpg
"""
import argparse
import base64
import csv
import functools
import http.server
import json
import os
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGE_DIR = Path(__file__).parent / "sdk_page"

CONNECT_JS = """async () => {
    const sdk = await Promise.race([window.sdkReady, new Promise((_, r) => setTimeout(() => r('connect timeout'), 90000))]);
    window.sdk = sdk;
    const model = await sdk.Model.getDetails();
    const sweeps = await new Promise(resolve => {
        const sub = sdk.Sweep.data.subscribe({ onCollectionUpdated(c) { sub.cancel(); resolve(Object.values(c)); } });
    });
    return { model, sweeps };
}"""

# Move to the sweep facing a fixed world direction, so every panorama has the same orientation
MOVE_JS = """async (id) => {
    // Retry while the intro flight or a previous move is still running
    for (let attempt = 0; ; attempt++) {
        try {
            return await window.sdk.Sweep.moveTo(id, { transition: window.sdk.Sweep.Transition.INSTANT, rotation: { x: 0, y: 0 } });
        } catch (e) {
            if (attempt >= 30 || !String(e).includes('transition')) throw e;
            await new Promise(r => setTimeout(r, 1000));
        }
    }
}"""

CAPTURE_JS = """async ([w, h]) => {
    // Showcase can reject the command ("not a valid command") until the viewer has fully started
    for (let attempt = 0; ; attempt++) {
        try {
            return await window.sdk.Renderer.takeEquirectangular({ width: w, height: h }, { mattertags: false, sweeps: false });
        } catch (e) {
            if (attempt >= 30) throw e;
            await new Promise(r => setTimeout(r, 2000));
        }
    }
}"""


def start_server():
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):  # request lines contain the SDK key: never log them
            pass

    handler = functools.partial(QuietHandler, directory=str(PAGE_DIR))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def save_data_url(data_url, path):
    path.write_bytes(base64.b64decode(data_url.split(",", 1)[1]))


def write_csv(sweeps, path):
    fields = ["id", "uuid", "floor_id", "floor_seq", "room_id", "x", "y", "z", "rx", "ry", "rz", "floor_x", "floor_y", "floor_z", "neighbors"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in sweeps:
            pos, rot, puck = s["position"], s["rotation"], s.get("puckPosition") or {}
            writer.writerow({
                "id": s["id"], "uuid": s.get("uuid"),
                "floor_id": (s.get("floorInfo") or {}).get("id"), "floor_seq": (s.get("floorInfo") or {}).get("sequence"),
                "room_id": (s.get("roomInfo") or {}).get("id"),
                "x": pos["x"], "y": pos["y"], "z": pos["z"], "rx": rot["x"], "ry": rot["y"], "rz": rot["z"],
                "floor_x": puck.get("x"), "floor_y": puck.get("y"), "floor_z": puck.get("z"),
                "neighbors": " ".join(s.get("neighbors") or []),
            })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_id")
    ap.add_argument("--out", default="data", type=Path)
    ap.add_argument("--width", type=int, default=4096, help="equirect width (height = width / 2)")
    ap.add_argument("--settle", type=float, default=4.0, help="seconds to wait at each sweep for high-res tiles")
    ap.add_argument("--limit", type=int, help="only capture the first N sweeps (for testing)")
    ap.add_argument("--images-to", type=Path, help="save only the panoramas, directly into this folder (no metadata)")
    args = ap.parse_args()

    key = os.environ.get("MATTERPORT_SDK") or sys.exit("Set MATTERPORT_SDK (source .env)")
    out = args.out / args.model_id
    image_dir = args.images_to or out / "equirect"
    image_dir.mkdir(parents=True, exist_ok=True)

    server = start_server()
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        page.set_default_timeout(180000)
        page.goto(f"http://localhost:{server.server_address[1]}/?m={args.model_id}&key={key}")

        data = page.evaluate(CONNECT_JS)
        sweeps = [s for s in data["sweeps"] if s.get("enabled", True)]
        if not args.images_to:
            (out / "model.json").write_text(json.dumps(data["model"], indent=2))
            (out / "sweeps.json").write_text(json.dumps(sweeps, indent=2))
            write_csv(sweeps, out / "sweeps.csv")
        print(f"{data['model']['name'].strip()}: {len(sweeps)} sweeps")

        todo = sweeps[: args.limit] if args.limit else sweeps
        for i, s in enumerate(todo, 1):
            path = image_dir / f"{s['id']}.jpg"
            if path.exists():
                continue
            t0 = time.time()
            page.evaluate(MOVE_JS, s["id"])
            time.sleep(args.settle)
            save_data_url(page.evaluate(CAPTURE_JS, [args.width, args.width // 2]), path)
            print(f"  [{i}/{len(todo)}] {s['id']} ({time.time() - t0:.1f}s)")

        browser.close()
    server.shutdown()


if __name__ == "__main__":
    main()