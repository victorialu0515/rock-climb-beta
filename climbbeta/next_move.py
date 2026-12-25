"""Step 3 - next-move recommendation (ported from victorialu0515/poseScore).

Given the holds from step 1 (empty-wall photo) and the climber's 17 keypoints
from step 2, this:
  1. matches each hand/foot to the hold it is on (on the chosen route),
     widening the search margin until something is found,
  2. builds one candidate row for every hold a limb could reach next,
  3. scores every candidate with the trained Ridge model (pose_score.joblib)
     using exactly the features from poseScore's feature_engineering(),
  4. returns all candidates ranked, best first.

Differences from the Lambda: no DynamoDB/S3, search loops are bounded (the
Lambda could spin forever if a limb had no hold on the route), the hidden
right hand uses the same widening search as the left, and the route can be
picked automatically from where the climber's limbs are.
"""
from __future__ import annotations

import math
import threading

import joblib
import numpy as np

from . import MODELS_DIR

LIMBS = ["left_hand", "right_hand", "left_foot", "right_foot"]
# A hand or foot more than this many body-sizes from its matched hold is "not on it".
OFF_ROUTE_DISTANCE = 0.35
LIMB_LABELS = {"left_hand": "Left hand", "right_hand": "Right hand",
               "left_foot": "Left foot", "right_foot": "Right foot"}
# COCO keypoint indices
L_SHOULDER, R_SHOULDER, L_EAR, R_EAR = 5, 6, 3, 4
L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 7, 8, 9, 10
L_HIP, R_HIP, L_ANKLE, R_ANKLE = 11, 12, 15, 16
L_KNEE, R_KNEE = 13, 14
FOOT_REACH = 0.3  # the foot is past the ankle: ankle + 0.3 * (ankle - knee) (tuned on The Way Up)

_model = None
_lock = threading.Lock()


def get_model():
    global _model
    with _lock:
        if _model is None:
            _model = joblib.load(MODELS_DIR / "pose_score.joblib")
    return _model


def _exists(v: float) -> bool:
    return v > 0


def _in_box(point, rocks, error):
    """IDs of holds whose (box + error margin) contains point. Same rule as poseScore.inBox."""
    px, py = point
    hits = []
    for r in rocks:
        x, y, w, h = r["bbox"]
        if x - w / 2 - error < px < x + w / 2 + error and y - h / 2 - error < py < y + h / 2 + error:
            hits.append(r["id"])
    return hits


def _closest(point, ids, by_id):
    px, py = point
    return min(ids, key=lambda i: math.hypot(by_id[i]["bbox"][0] - px, by_id[i]["bbox"][1] - py))


def _search(point, rocks, by_id, person_size, start, limit):
    """Widen the margin from `start` (fraction of body size) until a hold is hit."""
    err = start
    while err <= limit:
        hits = _in_box(point, rocks, person_size * err)
        if hits:
            return _closest(point, hits, by_id) if len(hits) > 1 else hits[0]
        err += 0.02
    return None


def _person_size(poses: np.ndarray) -> float:
    lm = poses.copy()
    xs, ys = lm[:, 0], lm[:, 1]
    if not (xs > 0).any() or not (ys > 0).any():
        return 0.0
    lm[lm[:, 0] <= 0, 0] = xs[xs > 0].mean()
    lm[lm[:, 1] <= 0, 1] = ys[ys > 0].mean()
    return float(max(np.ptp(lm[:, 0]), np.ptp(lm[:, 1])))


def _torso_point(poses):
    x = (min(poses[L_SHOULDER][0], poses[R_SHOULDER][0]) + max(poses[L_HIP][0], poses[R_HIP][0])) / 2
    y = (min(poses[L_SHOULDER][1], poses[R_SHOULDER][1], poses[L_EAR][1], poses[R_EAR][1])
         + max(poses[L_HIP][1], poses[R_HIP][1])) / 2
    return x, y


def match_limbs(poses: np.ndarray, rocks: list[dict], person_size: float, image_height: float):
    """Which hold each limb is on (poseScore.getStart). Returns dict limb -> hold id or None."""
    by_id = {r["id"]: r for r in rocks}
    limit_hidden = (image_height / 2.5) / max(person_size, 1)
    tx, ty = _torso_point(poses)
    out = {}

    for limb, wrist, elbow, side in (("left_hand", L_WRIST, L_ELBOW, -1),
                                     ("right_hand", R_WRIST, R_ELBOW, +1)):
        if _exists(poses[wrist][0]):
            out[limb] = _search(tuple(poses[wrist]), rocks, by_id, person_size, 0.05, 1.0)
        else:
            # Hidden hand: look beside the torso, then fall back to the elbow.
            guess = (tx + side * person_size * 0.05, ty)
            hits = _in_box(guess, rocks, person_size * 0.08)
            if len(hits) > 1 and _exists(poses[elbow][0]):
                near = _in_box(tuple(poses[elbow]), rocks, person_size * 0.08)
                hits = near or hits
            out[limb] = hits[0] if hits else _search(guess, rocks, by_id, person_size, 0.08, limit_hidden)

    for limb, ankle, knee in (("left_foot", L_ANKLE, L_KNEE), ("right_foot", R_ANKLE, R_KNEE)):
        pt = _foot_point(poses, ankle, knee)
        out[limb] = _search(pt, rocks, by_id, person_size, 0.05, 1.0) if pt else None
    return out


def _foot_point(poses, ankle: int, knee: int):
    """The foot is past the ankle, along the shin (FOOT_REACH, tuned on The Way Up)."""
    if not _exists(poses[ankle][0]):
        return None
    a, k = np.asarray(poses[ankle], float), np.asarray(poses[knee], float)
    return tuple(a + FOOT_REACH * (a - k)) if _exists(k[0]) else tuple(a)


def _limb_points(poses: np.ndarray) -> list:
    """Where the hands and feet are: wrists as-is, feet pushed past the ankle along the shin."""
    pts = [tuple(poses[w]) for w in (L_WRIST, R_WRIST) if _exists(poses[w][0])]
    return pts + [p for p in (_foot_point(poses, L_ANKLE, L_KNEE), _foot_point(poses, R_ANKLE, R_KNEE)) if p]


def _box_distance(p, r) -> float:
    cx, cy, w, h = r["bbox"]
    return float(math.hypot(max(abs(p[0] - cx) - w / 2, 0), max(abs(p[1] - cy) - h / 2, 0)))


def climber_fit(poses, rocks: list[dict]) -> float:
    """How well a person's hands and feet sit on holds (lower = more likely the climber).

    Pose models pick the clearest person in a photo, which is often someone standing
    on the ground rather than the small climber up the wall.
    """
    poses = np.asarray(poses, float)
    pts = _limb_points(poses)
    if len(pts) < 2 or not rocks:
        return float("inf")
    size = max(_person_size(poses), 1.0)
    return float(np.mean([min(min(_box_distance(p, r) for r in rocks) / size, 1.0) for p in pts])) \
        + 0.25 * (4 - len(pts))


def pick_climber(people_poses: list, rocks: list[dict]) -> int:
    """Index of the detected person most likely to be the climber."""
    if len(people_poses) <= 1:
        return 0
    return int(np.argmin([climber_fit(p, rocks) for p in people_poses]))


def choose_track(poses: np.ndarray, holds: dict) -> int:
    """Pick the route whose holds sit closest to the climber's visible hands and feet."""
    pts = [poses[i] for i in (L_WRIST, R_WRIST, L_ANKLE, R_ANKLE) if _exists(poses[i][0])]
    if not pts or not holds["rocks"]:
        return holds.get("track_chosen", 0)
    best, best_cost = None, float("inf")
    for t in {r["track"] for r in holds["rocks"]}:
        track = [r for r in holds["rocks"] if r["track"] == t]
        if len(track) < 3:
            continue
        cost = sum(min(math.hypot(r["bbox"][0] - p[0], r["bbox"][1] - p[1]) for r in track) for p in pts)
        if cost < best_cost:
            best, best_cost = t, cost
    return best if best is not None else holds.get("track_chosen", 0)


def _features(cur: dict, nxt: dict, center, size) -> dict:
    """poseScore.feature_engineering() for a single candidate, without the CSV round-trip."""
    f = {}
    lhx, lhy = cur["left_hand"]; rhx, rhy = cur["right_hand"]
    lfx, lfy = cur["left_foot"]; rfx, rfy = cur["right_foot"]
    f["left_foot_delta_x"] = (lfx - lhx) / size
    f["left_foot_delta_y"] = (lfy - lhy) / size
    f["left_hand_delta_x"] = (lhx - rhx) / size
    f["left_hand_delta_y"] = (lhy - rhy) / size
    f["right_foot_delta_x"] = (rfx - rhx) / size
    f["right_foot_delta_y"] = (rfy - rhy) / size
    f["right_hand_delta_x"] = (rhx - nxt["right_hand"][0]) / size
    f["right_hand_delta_y"] = (rhy - nxt["right_hand"][1]) / size
    for part in ("left_hand", "left_foot", "right_foot"):
        f[f"{part}_move_delta_x"] = (nxt[part][0] - cur[part][0]) / size
        f[f"{part}_move_delta_y"] = (nxt[part][1] - cur[part][1]) / size
    for part in LIMBS:
        f[f"{part}_relative_x"] = (cur[part][0] - center[0]) / size
        f[f"{part}_relative_y"] = (cur[part][1] - center[1]) / size
    return f


def recommend(poses, holds: dict, track: int | None = None, top_k: int = 5,
              pose_size: tuple[int, int] | None = None, people: list | None = None) -> dict:
    """Run step 3.

    poses: 17 [x, y] keypoints in the climber photo ([0, 0] = not visible)
    holds: output of holds.detect_holds() on the empty-wall photo
    track: route id, or None to pick it from the climber's position
    pose_size: (w, h) of the climber photo, used to rescale holds if the two
               photos have different resolutions
    people: every detected person's keypoints; the one whose hands and feet best fit
            the holds is used as the climber (returned as "person")
    """
    rocks_all = holds["rocks"]
    if pose_size and (pose_size[0] != holds["image_width"] or pose_size[1] != holds["image_height"]):
        sx, sy = pose_size[0] / holds["image_width"], pose_size[1] / holds["image_height"]
        rocks_all = [{**r, "bbox": [r["bbox"][0] * sx, r["bbox"][1] * sy, r["bbox"][2] * sx, r["bbox"][3] * sy]}
                     for r in rocks_all]
        holds = {**holds, "rocks": rocks_all}
    person = pick_climber(people, rocks_all) if people else 0
    if people:
        poses = people[person]
    poses = np.array(poses, dtype=float)
    image_height = pose_size[1] if pose_size else holds["image_height"]

    auto = track is None
    if auto:
        track = choose_track(poses, holds)
    rocks = [r for r in rocks_all if r["track"] == track]
    by_id = {r["id"]: r for r in rocks}

    base = {"track": track, "track_auto": auto, "current": {}, "candidates": [], "best": None, "person": person}
    size = _person_size(poses)
    if size <= 0 or len(rocks) == 0:
        base["message"] = "No climber pose or no holds on this route."
        return base

    on = match_limbs(poses, rocks, size, image_height)
    base["current"] = {k: v for k, v in on.items()}
    missing = [LIMB_LABELS[k] for k, v in on.items() if v is None]
    if missing:
        base["message"] = f"Couldn't place {', '.join(missing)} on a hold of this route. Try another route."
        return base

    # If the matched holds are far from the visible hands and feet, the climber isn't on this
    # route; scoring "moves" from holds they aren't touching would be nonsense.
    far = []
    points = {"left_hand": tuple(poses[L_WRIST]) if _exists(poses[L_WRIST][0]) else None,
              "right_hand": tuple(poses[R_WRIST]) if _exists(poses[R_WRIST][0]) else None,
              "left_foot": _foot_point(poses, L_ANKLE, L_KNEE), "right_foot": _foot_point(poses, R_ANKLE, R_KNEE)}
    for limb, pt in points.items():
        if pt:
            r = by_id[on[limb]]
            d = math.hypot(r["bbox"][0] - pt[0], r["bbox"][1] - pt[1]) / size
            base.setdefault("limb_distance", {})[limb] = round(d, 3)
            if d > OFF_ROUTE_DISTANCE:
                far.append(LIMB_LABELS[limb].lower())
    if len(far) >= 2:
        base["off_route"] = True
        base["far_limbs"] = far
        base["message"] = (f"The climber's {' and '.join(far)} aren't near any hold of this route."
                           if len(far) < 4 else "The climber's hands and feet aren't near any hold of this route.")
        return base

    cur = {k: (int(by_id[v]["bbox"][0]), int(by_id[v]["bbox"][1])) for k, v in on.items()}
    cx = float((min(poses[L_SHOULDER][0], poses[R_SHOULDER][0]) + max(poses[L_HIP][0], poses[R_HIP][0])) / 2)
    cy = float((min(poses[L_SHOULDER][1], poses[R_SHOULDER][1]) + max(poses[L_HIP][1], poses[R_HIP][1])) / 2)
    used = set(on.values())
    feet = {on["left_foot"], on["right_foot"]}

    rows, meta = [], []
    for limb in LIMBS:
        is_hand = limb.endswith("hand")
        radius = 0.8 if is_hand else 0.7
        cur_hold = by_id[on[limb]]
        for r in rocks:
            x, y = r["bbox"][0], r["bbox"][1]
            if math.hypot(cx - x, cy - y) >= size * radius:
                continue
            if is_hand:
                ok = r["id"] != on[limb] and r["id"] not in feet and cur_hold["bbox"][1] - y > size * -0.05
            else:
                ok = r["id"] not in used and y - cy > size * -0.04
            if not ok:
                continue
            nxt = dict(cur)
            nxt[limb] = (int(x), int(y))
            rows.append(_features(cur, nxt, (cx, cy), size))
            meta.append({"limb": limb, "label": LIMB_LABELS[limb], "from": on[limb], "to": r["id"]})

    # Every reachable hold per limb, unranked: what the page shows as "options".
    base["options"] = {limb: [m["to"] for m in meta if m["limb"] == limb] for limb in LIMBS}
    base["person_size"] = size

    # Moves ranked by the model trained on real climbs (models/next_move.joblib).
    from . import move_model
    short = {"left_hand": "lh", "right_hand": "rh", "left_foot": "lf", "right_foot": "rf"}
    state = {short[l]: move_model.hold_from_rock(by_id[on[l]]) for l in LIMBS}
    ranked = move_model.rank(state, [move_model.hold_from_rock(r) for r in rocks], size)
    long = {v: k for k, v in short.items()}
    # Same limb to holds that touch (e.g. a hold and the screw-on next to it) is one choice, not two:
    # merge their probability into the higher-ranked one so the top moves are genuinely different.
    centre = {r["id"]: np.array(r["bbox"][:2], float) for r in rocks}
    merged: list[dict] = []
    for m in ranked:
        twin = next((k for k in merged if k["limb"] == m["limb"]
                     and np.linalg.norm(centre[k["to"]] - centre[m["to"]]) < 0.12 * size), None)
        if twin:
            twin["p"] += m["p"]
        else:
            merged.append(dict(m))
    base["likely"] = [{"limb": long[m["limb"]], "label": LIMB_LABELS[long[m["limb"]]], "from": on[long[m["limb"]]],
                       "to": m["to"], "p": m["p"]} for m in merged[:top_k]]
    bundle = move_model.get_bundle()
    base["likely_metrics"] = bundle["metrics"] if bundle else None
    if not rows:
        base["message"] = "No reachable holds on this route (maybe the climber is near the top)."
        return base

    model = get_model()
    cols = list(model.feature_names_in_)
    import pandas as pd

    X = pd.DataFrame(rows)[cols]
    scores = model.predict(X)
    order = np.argsort(scores)[::-1]
    lo, hi = float(scores.min()), float(scores.max())
    cands = []
    for rank, i in enumerate(order[:top_k]):
        c = dict(meta[i])
        c["score"] = float(scores[i])
        c["confidence"] = 1.0 if hi == lo else (float(scores[i]) - lo) / (hi - lo)
        c["rank"] = rank + 1
        cands.append(c)

    base["candidates"] = cands
    base["best"] = cands[0]
    # How clearly the best move beats the runner-up, as a share of the score range:
    # 1 = only one option (or a runaway winner), near 0 = a coin flip.
    base["margin"] = 1.0 if len(order) < 2 or hi == lo else (float(scores[order[0]] - scores[order[1]])) / (hi - lo)
    base["runner_up"] = cands[1] if len(cands) > 1 else None
    base["person_size"] = size
    base["center"] = [cx, cy]
    base["num_candidates"] = len(rows)
    b = cands[0]
    base["message"] = f"Move your {b['label'].lower()} from hold #{b['from']} to hold #{b['to']}."
    return base
