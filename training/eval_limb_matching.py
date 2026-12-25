"""How often does the app put each hand and foot on the right hold?

Uses The Way Up's 720p videos and labels (training/fetch_wayup_labels.py --videos-720p):
every ~0.5 s of each climb, the labels say which hold each limb is on. We run
the app's pose model on that frame and compare its hold assignment with the
label, using the dataset's own hold boxes (so hold detection isn't part of
this test: it isolates the pose -> hold step).

    python training/eval_limb_matching.py            # runs pose once (cached), then scores methods

Methods compared:
  app        climbbeta.next_move.match_limbs, what the site does today
  nearest    nearest hold to the wrist / ankle keypoint
  reach k    the hand is past the wrist and the foot past the ankle: wrist + k*(wrist - elbow),
             ankle + k*(ankle - knee), then the nearest hold
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LIMBS = {"lh": "left_hand", "rh": "right_hand", "lf": "left_foot", "rf": "right_foot"}
KP = {"lh": (9, 7), "rh": (10, 8), "lf": (15, 13), "rf": (16, 14)}  # (wrist/ankle, elbow/knee) COCO ids


def load_usage(path: Path):
    """[(limb, hold id or None for wall, start, end, [(occ_start, occ_end)])]."""
    rows = []
    with open(path) as f:
        for r in list(csv.reader(f))[1:]:
            m = re.match(r"\s*([lr][hf])\s*(\w+)\s*$", r[0])
            if not m or not r[1].strip().isdigit() or not r[2].strip().isdigit():
                continue
            occ = [tuple(int(v) for v in part.split("-")) if "-" in part else (int(part), int(part))
                   for part in re.findall(r"\d+(?:-\d+)?", r[3] if len(r) > 3 else "")]
            hold = int(m.group(2)) if m.group(2).isdigit() else None
            rows.append((m.group(1), hold, int(r[1]), int(r[2]), occ))
    return rows


def labels_at(rows, frame):
    """limb -> (hold id, occluded) for limbs on exactly one hold at this frame."""
    out = {}
    for limb in LIMBS:
        active = [r for r in rows if r[0] == limb and r[2] <= frame <= r[3]]
        if len(active) == 1 and active[0][1] is not None:
            occluded = any(a <= frame <= b for a, b in active[0][4])
            out[limb] = (active[0][1], occluded)
    return out


def run_pose(data: Path, cache: Path, step: int):
    import cv2

    from climbbeta.pose import estimate_pose
    out = json.loads(cache.read_text()) if cache.exists() else {}
    for climb in sorted(p for p in data.iterdir() if p.is_dir()):
        for route in ("green", "orange"):
            key = f"{climb.name}/{route}"
            if key in out or not (climb / f"{route}.mp4").exists():
                continue
            rows = load_usage(climb / f"{route}_holdUsage.csv")
            cap = cv2.VideoCapture(str(climb / f"{route}.mp4"))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frames = []
            for f in range(0, n, step):
                lab = labels_at(rows, f)
                if len(lab) < 2:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, img = cap.read()
                if not ok:
                    break
                people = estimate_pose(img, max_people=3)["people"]
                if people:
                    frames.append({"frame": f, "labels": lab, "poses": people[0]["poses"],
                                   "people": [{"poses": q["poses"], "score": q["score"]} for q in people]})
            out[key] = frames
            cache.write_text(json.dumps(out))
            print(f"{key}: {len(frames)} frames", flush=True)
    return out


def hold_rocks(climb_dir: Path, route: str):
    holds = json.loads((climb_dir / f"{route}_routeAnnotation.json").read_text())["holds"]
    rocks = []
    for i, h in enumerate(holds):
        x1, y1 = h["topLeftCorner"]["x"], h["topLeftCorner"]["y"]
        x2, y2 = h["bottomRightCorner"]["x"], h["bottomRightCorner"]["y"]
        rocks.append({"id": i, "bbox": [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], "track": 0})
    return rocks


def _box_dist(p, r):
    cx, cy, w, h = r["bbox"]
    dx = max(abs(p[0] - cx) - w / 2, 0); dy = max(abs(p[1] - cy) - h / 2, 0)
    return float(np.hypot(dx, dy))


def nearest(p, rocks):
    return min(rocks, key=lambda r: (_box_dist(p, r), np.hypot(p[0] - r["bbox"][0], p[1] - r["bbox"][1])))["id"]


def assign(poses, rocks, method, k=0.0, kf=None, people=None):
    from climbbeta.next_move import _person_size, match_limbs, pick_climber
    if method == "app+pick":  # the site after this change: pick the climber, then match
        if people:
            poses = people[pick_climber([q["poses"] for q in people], rocks)]["poses"]
        method = "app"
    poses = np.asarray(poses, float)
    if method == "app":
        m = match_limbs(poses, rocks, _person_size(poses), 1280)
        return {l: m.get(n) for l, n in LIMBS.items()}
    out = {}
    for limb, (end, mid) in KP.items():
        e, mi = poses[end], poses[mid]
        if e[0] <= 0:
            out[limb] = None
            continue
        kk = k if limb[1] == "h" else (k if kf is None else kf)
        p = e + kk * (e - mi) if mi[0] > 0 else e
        out[limb] = nearest(p, rocks)
    return out


def score(data, frames_by_climb, method, **kw):
    hit = {"h": [0, 0], "f": [0, 0], "h_occ": [0, 0], "f_occ": [0, 0]}
    for key, frames in frames_by_climb.items():
        climb, route = key.split("/")
        rocks = hold_rocks(data / climb, route)
        for fr in frames:
            got = assign(fr["poses"], rocks, method, people=fr.get("people"), **kw)
            for limb, (hold, occ) in fr["labels"].items():
                b = limb[1] + ("_occ" if occ else "")
                hit[b][0] += got.get(limb) == hold
                hit[b][1] += 1
    acc = lambda a: a[0] / max(a[1], 1)
    return {"hands": acc(hit["h"]), "feet": acc(hit["f"]), "hands_hidden": acc(hit["h_occ"]),
            "feet_hidden": acc(hit["f_occ"]),
            "all_visible": (hit["h"][0] + hit["f"][0]) / max(hit["h"][1] + hit["f"][1], 1),
            "n": {b: v[1] for b, v in hit.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "the-way-up")
    ap.add_argument("--step", type=int, default=12, help="frames between samples (25 fps video)")
    a = ap.parse_args()
    cache = a.data / "pose_cache_people.json"
    frames = run_pose(a.data, cache, a.step)
    total = sum(len(v) for v in frames.values())
    print(f"\n{total} frames from {len(frames)} climbs\n")

    rows = {"app (first person)": score(a.data, frames, "app"),
            "app + pick climber": score(a.data, frames, "app+pick"),
            "nearest to keypoint": score(a.data, frames, "nearest")}
    grid = {}
    for kh in (0.1, 0.2, 0.3, 0.4, 0.5):
        for kf in (0.0, 0.1, 0.2, 0.3):
            grid[(kh, kf)] = score(a.data, frames, "reach", k=kh, kf=kf)
    best = max(grid, key=lambda g: grid[g]["all_visible"])
    rows[f"reach (hand {best[0]:g}, foot {best[1]:g})"] = grid[best]
    n = rows["app (first person)"]["n"]
    print(f"{'method':28s} | {'hands':>6s} {'feet':>6s} | {'hidden hands':>12s} {'hidden feet':>11s}   "
          f"(visible: {n['h']} hands, {n['f']} feet; hidden: {n['h_occ']} hands, {n['f_occ']} feet)")
    for name, r in rows.items():
        print(f"{name:28s} | {r['hands']:6.1%} {r['feet']:6.1%} | {r['hands_hidden']:12.1%} {r['feet_hidden']:11.1%}")
    out = ROOT / "training" / "limb_matching_results.json"
    out.write_text(json.dumps({"rows": rows, "best_reach": best,
                               "grid": {f"{k[0]},{k[1]}": v["all_visible"] for k, v in grid.items()}}, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
