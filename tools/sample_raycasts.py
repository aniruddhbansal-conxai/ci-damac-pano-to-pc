"""EVALUATION ONLY: sample Matterport viewer-mesh hits around panos (Showcase SDK raycasts).

Never feed these points into the pipeline. For each sweep: move there, look in many directions,
raycast a screen grid in parallel (Renderer.getWorldPositionData), store hit points in the
Model API frame (z up) plus the SDK camera position.

usage: set -a; . ./.env; set +a
       .venv/bin/python tools/sample_raycasts.py <model_id> <out dir> <sweep id> [<sweep id> ...]
"""
import functools
import http.server
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

PAGE_DIR = Path(__file__).resolve().parents[1] / "sdk_page"
VW, VH, GX, GY = 1280, 720, 96, 54
VIEWS = [(0, y) for y in range(0, 360, 30)] + [(p, y) for p in (-45, 45) for y in range(0, 360, 60)] + [(-80, 0), (80, 0)]

JS_SETUP = """async () => { const sdk = await window.sdkReady; window.sdk = sdk;
  await sdk.App.state.waitUntil(s => s.phase === sdk.App.Phase.PLAYING); return true; }"""
JS_SWEEP = """async ([sweep, views, vw, vh, gx, gy]) => {
  const sdk = window.sdk, wait = ms => new Promise(r => setTimeout(r, ms));
  for (let a = 0; ; a++) { try { await sdk.Sweep.moveTo(sweep, {transition: sdk.Sweep.Transition.INSTANT, rotation: {x: 0, y: 0}}); break; }
    catch (e) { if (a > 30) throw e; await wait(1000); } }
  await wait(2500);
  for (let i = 0; i < 100; i++) { const d = await sdk.Renderer.getWorldPositionData({x: vw / 2, y: vh / 2}).catch(() => null); if (d && d.position) break; await wait(100); }
  const pose = await sdk.Camera.getPose(); const out = [];
  for (const [px, py] of views) {
    await sdk.Camera.setRotation({x: px, y: py}, {speed: 1000}).catch(() => {}); await wait(250);
    const pts = []; for (let i = 0; i < gy; i++) for (let j = 0; j < gx; j++) pts.push({x: (j + 0.5) / gx * vw, y: (i + 0.5) / gy * vh});
    const res = await Promise.all(pts.map(p => sdk.Renderer.getWorldPositionData(p).catch(() => null)));
    for (const r of res) if (r && r.position) out.push([r.position.x, r.position.y, r.position.z]);
  }
  return { cam: pose.position, sweep: pose.sweep, hits: out };
}"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):  # request lines contain the SDK key
        pass


def main(model_id, out_dir, sweeps):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(PAGE_DIR)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        page = b.new_page(viewport={"width": VW, "height": VH}); page.set_default_timeout(180000)
        page.goto(f"http://localhost:{srv.server_address[1]}/?m={model_id}&key={os.environ['MATTERPORT_SDK']}")
        print("loading viewer...", flush=True)
        page.evaluate(JS_SETUP)
        print("viewer ready", flush=True)
        for s in sweeps:
            t = time.time()
            r = page.evaluate(JS_SWEEP, [s, VIEWS, VW, VH, GX, GY])
            h = np.array(r["hits"], float)
            to_world = lambda a: np.stack([a[..., 0], -a[..., 2], a[..., 1]], -1)   # SDK y-up -> Model API z-up
            c = r["cam"]
            np.savez_compressed(out / f"{s}.npz", hits=to_world(h).astype(np.float32),
                                cam=to_world(np.array([c["x"], c["y"], c["z"]], float)), sweep=r["sweep"])
            print(f"{s}: {len(h)} hits, at sweep {r['sweep']}, {time.time() - t:.0f}s", flush=True)
        b.close()
    srv.shutdown()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
