"""The hand-scored moves from the original poseScore work (training/scored_moves.csv).

In 2024 the poseScore candidate generator dumped every reachable move for 18
climber photos on our own walls, and each was scored 0-100 by hand ("how good a
next move is this?"). That is 144 moves - small, but it's the only data from our
walls and it says how good a move is, not just which one a climber chose.

Here each photo becomes one *group*: the four limbs' current holds plus its
scored candidate moves, featurised exactly like The Way Up so both can train
one model. The sheet has no hold sizes, so `t_size` is left missing (NaN);
the gradient-boosted model handles that natively.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from wayup import PHOTO_FEATURES, candidate_features

COLS = {"lh": "leftHand", "rh": "rightHand", "lf": "leftFoot", "rf": "rightFoot"}
NEXT = {"lh": "nextLeftHand", "rh": "nextRightHand", "lf": "nextLeftFoot", "rf": "nextRightFoot"}


@dataclass
class Group:
    photo: str             # person_center string: one value per photo in the sheet
    size: float            # body size in pixels (skeleton extent, same as the app)
    state: dict            # limb -> hold (x, y up)
    moves: list            # [(limb, hold, score 0-1, raw row)]


def _hold(xy) -> SimpleNamespace:
    x, y = xy
    return SimpleNamespace(id=f"{x},{y}", x=float(x), y=-float(y), size=np.nan)  # image y grows down


def load_groups(path: Path) -> list[Group]:
    df = pd.read_csv(path)
    groups: dict[str, Group] = {}
    for _, r in df.iterrows():
        cur = {l: ast.literal_eval(r[c]) for l, c in COLS.items()}
        nxt = {l: ast.literal_eval(r[c]) for l, c in NEXT.items()}
        moved = [l for l in COLS if tuple(cur[l]) != tuple(nxt[l])]
        if len(moved) != 1:  # "stay put" rows or multi-limb moves: not a single next move
            continue
        key = f"{r['person_center']}|{sorted(cur.items())}"
        g = groups.setdefault(key, Group(r["person_center"], float(r["person_size"]),
                                         {l: _hold(cur[l]) for l in COLS}, []))
        g.moves.append((moved[0], _hold(nxt[moved[0]]), float(r["label"]) / 100, r))
    return [g for g in groups.values() if len(g.moves) >= 2]


def features(groups: list[Group], feats=PHOTO_FEATURES):
    """X, score (0-1), group index for every scored move."""
    X, s, gi = [], [], []
    for i, g in enumerate(groups):
        for limb, hold, score, _ in g.moves:
            f = candidate_features(g.state, limb, hold, g.size)
            X.append([f[k] for k in feats]); s.append(score); gi.append(i)
    return np.array(X, float), np.array(s), np.array(gi)


def as_weighted(X, s, weight: float):
    """A score of 0.65 becomes a positive example with weight 0.65 and a negative with 0.35."""
    return (np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))],
            np.r_[s, 1 - s] * weight)


def agreement(pred, s, gi) -> dict:
    """How well a model's ranking within each photo matches the hand scores."""
    from scipy.stats import spearmanr

    rhos, top_hit, pick_gain = [], [], []
    for g in np.unique(gi):
        m = gi == g
        p, t = pred[m], s[m]
        if len(set(t)) > 1:
            rhos.append(spearmanr(p, t).statistic)
        top_hit.append(t[np.argmax(p)] >= t.max() - 1e-9)            # picked one of the best-scored moves
        pick_gain.append((t[np.argmax(p)] - t.mean()) * 100)          # score of its pick vs. an average pick
    return {"spearman": float(np.nanmean(rhos)), "top1": float(np.mean(top_hit)),
            "pick_vs_avg": float(np.mean(pick_gain)), "photos": int(len(np.unique(gi)))}


def posescore_pred(groups: list[Group]) -> np.ndarray:
    """The deployed-until-now poseScore Ridge model on the same moves (pixel coords, y down)."""
    import joblib

    from climbbeta import MODELS_DIR
    from climbbeta.next_move import _features
    names = {"lh": "left_hand", "rh": "right_hand", "lf": "left_foot", "rf": "right_foot"}
    model = joblib.load(MODELS_DIR / "pose_score.joblib")
    rows = []
    for g in groups:
        cur = {names[l]: (h.x, -h.y) for l, h in g.state.items()}
        centre = ast.literal_eval(g.photo)
        for limb, hold, _, _ in g.moves:
            nxt = dict(cur); nxt[names[limb]] = (hold.x, -hold.y)
            rows.append(_features(cur, nxt, centre, g.size))
    return model.predict(pd.DataFrame(rows)[list(model.feature_names_in_)])
