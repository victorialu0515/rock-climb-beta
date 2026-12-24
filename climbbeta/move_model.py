"""Next-move model trained on real climbs (The Way Up, CC BY 4.0).

The model ranks every (limb, hold) move on the route given where the four limbs
are. Features are shared with training/train_next_move.py so the app and the
training code compute exactly the same thing.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np

from . import MODELS_DIR

LIMBS = ["lh", "rh", "lf", "rf"]

PHOTO_FEATURES = [
    "is_hand", "is_left", "dx", "dy", "dist", "up", "tx_body", "ty_body", "t_minus_top_hand",
    "t_minus_low_foot", "limb_minus_pair", "limb_rel_body", "t_size", "t_taken_by_other",
    "t_taken_by_same_type", "hand_span_after", "foot_span_after", "body_stretch_after",
]
VIDEO_FEATURES = PHOTO_FEATURES + ["moves_since", "moves_since_rank"]


def candidate_features(state: dict, limb: str, t, size: float, moves_since: dict | None = None) -> dict:
    """Features for moving `limb` from state[limb] to hold `t`. Anything with .x .y .size works
    (positions in a y-up frame), so the app can pass its own holds in pixel units with size = body size."""
    c = state[limb]
    pair = state[("r" if limb[0] == "l" else "l") + limb[1]]
    cx = np.mean([h.x for h in state.values()]); cy = np.mean([h.y for h in state.values()])
    top_hand = max(state["lh"].y, state["rh"].y); low_foot = min(state["lf"].y, state["rf"].y)
    after = dict(state); after[limb] = t
    taken = [l for l, h in state.items() if l != limb and h is not None and _same(h, t)]
    f = {
        "is_hand": float(limb[1] == "h"),
        "is_left": float(limb[0] == "l"),
        "dx": (t.x - c.x) / size,
        "dy": (t.y - c.y) / size,
        "dist": float(np.hypot(t.x - c.x, t.y - c.y)) / size,
        "up": float(t.y > c.y),
        "tx_body": (t.x - cx) / size,
        "ty_body": (t.y - cy) / size,
        "t_minus_top_hand": (t.y - top_hand) / size,
        "t_minus_low_foot": (t.y - low_foot) / size,
        "limb_minus_pair": (c.y - pair.y) / size,       # is this the lower of the two hands/feet?
        "limb_rel_body": (c.y - cy) / size,
        "t_size": t.size / size,
        "t_taken_by_other": float(bool(taken)),
        "t_taken_by_same_type": float(any(l[1] == limb[1] for l in taken)),
        "hand_span_after": float(np.hypot(after["lh"].x - after["rh"].x, after["lh"].y - after["rh"].y)) / size,
        "foot_span_after": float(np.hypot(after["lf"].x - after["rf"].x, after["lf"].y - after["rf"].y)) / size,
        "body_stretch_after": (max(after["lh"].y, after["rh"].y) - min(after["lf"].y, after["rf"].y)) / size,
    }
    if moves_since is not None:
        order = sorted(LIMBS, key=lambda l: -moves_since[l])
        f["moves_since"] = float(min(moves_since[limb], 6))
        f["moves_since_rank"] = float(order.index(limb))
    return f


def _same(a, b) -> bool:
    return getattr(a, "id", None) is not None and getattr(a, "id", None) == getattr(b, "id", None) \
        if hasattr(a, "id") and hasattr(b, "id") else (a.x == b.x and a.y == b.y)



_bundle = None
_lock = threading.Lock()


def get_bundle():
    global _bundle
    with _lock:
        if _bundle is None:
            import joblib
            path = MODELS_DIR / "next_move.joblib"
            _bundle = joblib.load(path) if path.exists() else False
    return _bundle or None


def rank(state: dict, holds: list, size: float) -> list[dict]:
    """Rank every move. state: limb ('lh'..) -> object with x, y (y up), size, id; holds: same kind.
    Returns [{limb, to, p}] sorted by p, where p is the share of the model's belief (sums to 1)."""
    b = get_bundle()
    if b is None:
        return []
    rows, meta = [], []
    for limb in LIMBS:
        for h in holds:
            if h.id == state[limb].id:
                continue
            f = candidate_features(state, limb, h, size)
            rows.append([f[k] for k in b["features"]])
            meta.append((limb, h.id))
    if not rows:
        return []
    p = b["model"].predict_proba(np.array(rows))[:, 1]
    p = p / p.sum()
    order = np.argsort(-p)
    return [{"limb": meta[i][0], "to": meta[i][1], "p": float(p[i])} for i in order]


def hold_from_rock(r: dict) -> SimpleNamespace:
    """App hold (pixel bbox, y down) -> y-up point the model understands."""
    cx, cy, w, h = r["bbox"]
    return SimpleNamespace(id=r["id"], x=float(cx), y=-float(cy), size=float(np.sqrt(w * h)))
