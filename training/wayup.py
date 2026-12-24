"""Turn The Way Up annotations into next-move training examples.

The Way Up (Maschek & Schedl, CVsports @ CVPR 2025, CC BY 4.0): 22 climbs by 10
climbers on two routes, with every hold each hand and foot used and when.
Get the labels with training/fetch_wayup_labels.py.

Each time a limb grabs a new hold we record one *decision*: where all four limbs
were just before (the state) and which limb went to which hold (the answer).
Candidates are every (limb, hold) pair on the route except the limb's current
hold, so a model has to pick the real move out of ~100 possibilities.

Positions are in centimetres on the wall (via the per-video homography), y up,
and features are scaled by the climber's height so they transfer to the app,
where we only know body size from the skeleton.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from climbbeta.move_model import PHOTO_FEATURES, VIDEO_FEATURES, candidate_features  # noqa: F401 (re-exported)

LIMBS = ["lh", "rh", "lf", "rf"]
APP_LIMB = {"lh": "left_hand", "rh": "right_hand", "lf": "left_foot", "rf": "right_foot"}


@dataclass
class Hold:
    id: int
    x: float      # cm from the left bolt line, y up from the bottom bolts
    y: float
    size: float   # sqrt of box area, cm
    px: tuple     # centre in video pixels (y down), for the poseScore baseline
    foothold: bool


@dataclass
class Decision:
    climb: str
    participant: int
    route: str
    height: float                   # climber height, cm
    state: dict                     # limb -> Hold
    limb: str                       # answer
    hold: int
    moves_since: dict = field(default_factory=dict)  # limb -> moves since it last moved (video-only signal)


def _to_world(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    p = H @ np.array([x, y, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def homography(bolts: dict) -> np.ndarray:
    """Image -> wall (cm) mapping from the bolt-hole correspondences.

    Dataset quirk: in most 4-point files the two *top* image points are listed
    right-then-left while the wall coordinates go left-then-right, which mirrors
    the top edge and makes the homography wildly projective (holds land metres
    off the wall). The stored "homography_mat" inherits the error, so we re-pair
    the points by position (bottom two by x, top two by x) and refit.
    """
    import cv2

    img = np.float32(bolts["img_coords"])
    world = np.float32([w[:2] for w in bolts["world_coords"]])
    if len(img) == 4:
        by_y = img[np.argsort(-img[:, 1])]                     # bottom first (image y grows down)
        bottom, top = by_y[:2][np.argsort(by_y[:2, 0])], by_y[2:][np.argsort(by_y[2:, 0])]
        w_by_y = world[np.argsort(world[:, 1])]                # bottom first (wall y grows up)
        w_bottom, w_top = w_by_y[:2][np.argsort(w_by_y[:2, 0])], w_by_y[2:][np.argsort(w_by_y[2:, 0])]
        return cv2.getPerspectiveTransform(np.vstack([bottom, top]), np.vstack([w_bottom, w_top]))
    H, _ = cv2.findHomography(img, world)
    return H


def load_holds(climb_dir: Path, route: str) -> dict[int, Hold]:
    H = homography(json.loads((climb_dir / f"{route}_bolt_holes.json").read_text()))
    holds = {}
    for i, h in enumerate(json.loads((climb_dir / f"{route}_routeAnnotation.json").read_text())["holds"]):
        x1, y1 = h["topLeftCorner"]["x"], h["topLeftCorner"]["y"]
        x2, y2 = h["bottomRightCorner"]["x"], h["bottomRightCorner"]["y"]
        cx, cy = _to_world(H, (x1 + x2) / 2, (y1 + y2) / 2)
        ax, ay = _to_world(H, x1, y1)
        bx, by = _to_world(H, x2, y2)
        holds[i] = Hold(i, cx, cy, float(np.sqrt(abs((bx - ax) * (by - ay)))), ((x1 + x2) / 2, (y1 + y2) / 2),
                        bool(h.get("isFoothold", False)))
    return holds


def load_events(climb_dir: Path, route: str) -> list[tuple[int, str, str]]:
    """(startFrame, limb, holdId or 'w'), sorted by time. Unparseable rows are skipped."""
    out = []
    with open(climb_dir / f"{route}_holdUsage.csv") as f:
        for row in list(csv.reader(f))[1:]:
            m = re.match(r"\s*([lr][hf])\s*(\w+)\s*$", row[0])
            if m and row[1].strip().isdigit():
                out.append((int(row[1]), m.group(1), m.group(2)))
    return sorted(out, key=lambda e: e[0])


def heights(root: Path) -> dict[int, float]:
    with open(root / "participant_form_data.csv") as f:
        return {int(r["Participant ID"]): float(r["height (in cm)"]) for r in csv.DictReader(f)}


def load_decisions(root: Path) -> tuple[list[Decision], dict[tuple[str, str], dict[int, Hold]]]:
    hts = heights(root)
    decisions, routes = [], {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("p")):
        pid = int(re.match(r"p(\d+)", d.name).group(1))
        for route in ("green", "orange"):
            holds = load_holds(d, route)
            routes[(d.name, route)] = holds
            current: dict[str, Hold] = {}
            last_move: dict[str, int] = {}
            n = 0
            for _, limb, hid in load_events(d, route):
                if hid == "w" or int(hid) not in holds:
                    continue  # smearing on the wall: no hold to predict
                hold = holds[int(hid)]
                if len(current) == 4 and current[limb].id != hold.id:
                    decisions.append(Decision(d.name, pid, route, hts[pid], dict(current), limb, hold.id,
                                              {l: n - last_move.get(l, -1) for l in LIMBS}))
                    n += 1
                if limb not in current or current[limb].id != hold.id:
                    last_move[limb] = n
                current[limb] = hold
    return decisions, routes


# --------------------------------------------------------------------------- features

def candidates(dec: Decision, holds: dict[int, Hold], video: bool = False):
    """Yield (limb, hold_id, features, is_answer) for every possible move in a decision."""
    for limb in LIMBS:
        for h in holds.values():
            if h.id == dec.state[limb].id:
                continue
            f = candidate_features(dec.state, limb, h, dec.height, dec.moves_since if video else None)
            yield limb, h.id, f, (limb == dec.limb and h.id == dec.hold)
