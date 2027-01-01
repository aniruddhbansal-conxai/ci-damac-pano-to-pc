"""Load a Matterport capture folder (panos.json + capture_meta.json).

World frame = Model API frame: z up, metres, origin at scan 0.
SDK (y up) -> world: (x, y, z)_world = (sdk.x, -sdk.z, sdk.y).
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np


@dataclasses.dataclass
class Pano:
    sweep_id: str
    index: int
    image: Path
    center: np.ndarray        # camera centre, world (z up)
    floor_point: np.ndarray   # point on the floor under the camera, world
    floor_seq: int
    floor_name: str | None
    room: str
    neighbors: list[str]
    placement: str
    alignment: str
    rotation: np.ndarray      # Model API quaternion as a 3x3 matrix (z up)

    @property
    def height(self) -> float:
        return float(self.center[2] - self.floor_point[2])

    @property
    def tilt(self) -> np.ndarray:
        """Tilt part of the scan rotation, in the world frame (heading removed)."""
        R = self.rotation
        h = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(h), np.sin(h)
        return R @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T


def sdk_to_world(p: dict) -> np.ndarray:
    return np.array([p["x"], -p["z"], p["y"]], float)


def quat_matrix(q: dict) -> np.ndarray:
    x, y, z, w = (float(q[k]) for k in ("x", "y", "z", "w"))
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@dataclasses.dataclass
class Capture:
    name: str
    root: Path
    panos: list[Pano]

    def by_id(self) -> dict[str, Pano]:
        return {p.sweep_id: p for p in self.panos}

    def neighbor_pairs(self) -> list[tuple[str, str]]:
        ids = self.by_id()
        pairs = {tuple(sorted((p.sweep_id, n))) for p in self.panos for n in p.neighbors if n in ids}
        return sorted(pairs)


def load_capture(root: str | Path, check: bool = True) -> Capture:
    root = Path(root)
    meta = json.loads((root / "panos.json").read_text())
    api = json.loads((root / "capture_meta.json").read_text()).get("panos", {})
    panos = []
    for r in meta["panos"]:
        c = sdk_to_world(r["position"])
        if check and r["sweep_id"] in api:
            a = api[r["sweep_id"]]["position"]
            ca = np.array([a["x"], a["y"], a["z"]], float)
            assert np.allclose(c, ca, atol=1e-3), (r["sweep_id"], c, ca)
            qa = quat_matrix(api[r["sweep_id"]]["rotation"])
            assert np.allclose(quat_matrix(r["rotation_quaternion"]), qa, atol=1e-6), r["sweep_id"]
        panos.append(Pano(
            sweep_id=r["sweep_id"], index=r["capture_index"], image=root / r["image"],
            center=c, floor_point=sdk_to_world(r["puck_position"]),
            floor_seq=r["floor_sequence"], floor_name=r["floor_name"], room=r["room_label"],
            neighbors=list(r["neighbors"]), placement=r["placement_type"],
            alignment=r["alignment_type"], rotation=quat_matrix(r["rotation_quaternion"])))
    return Capture(name=meta["capture"], root=root, panos=panos)
