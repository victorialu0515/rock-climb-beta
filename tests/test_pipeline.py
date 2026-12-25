"""End-to-end checks for the three steps.  Run:  .venv/bin/python -m pytest -q"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from climbbeta.holds import detect_holds  # noqa: E402
from climbbeta.next_move import recommend  # noqa: E402
from climbbeta.pose import estimate_pose  # noqa: E402

SETS = sorted(p.name for p in (ROOT / "examples").iterdir() if p.is_dir())


@pytest.fixture(scope="module")
def results():
    out = {}
    for s in SETS:
        wall = cv2.imread(str(ROOT / "examples" / s / "wall.jpg"))
        climber = cv2.imread(str(ROOT / "examples" / s / "climber-1.jpg"))
        out[s] = (wall, climber, detect_holds(wall), estimate_pose(climber))
    return out


@pytest.mark.parametrize("s", SETS)
def test_holds_found(results, s):
    wall, _, holds, _ = results[s]
    assert len(holds["rocks"]) >= 20
    assert holds["image_width"] == wall.shape[1]
    for r in holds["rocks"]:
        cx, cy, w, h = r["bbox"]
        assert 0 <= cx <= wall.shape[1] and 0 <= cy <= wall.shape[0]
        assert r["track"] in {t["track"] for t in holds["tracks"]}
    if holds["model"] == "outlines":
        # the segmentation model traces every hold, inside the image
        assert sum(r["outline"] is not None for r in holds["rocks"]) >= 0.95 * len(holds["rocks"])
        for r in holds["rocks"]:
            for x, y in r["outline"] or []:
                assert -1 <= x <= wall.shape[1] + 1 and -1 <= y <= wall.shape[0] + 1
    else:
        assert all(r["outline"] is None for r in holds["rocks"])


def test_original_detector_still_available(results):
    from climbbeta.holds import detect_holds
    wall = results[SETS[0]][0]
    boxes = detect_holds(wall, model="boxes")
    assert boxes["model"] == "boxes" and len(boxes["rocks"]) >= 20


@pytest.mark.parametrize("s", SETS)
def test_climber_found(results, s):
    _, climber, _, pose = results[s]
    assert len(pose["people"]) == 1
    p = pose["people"][0]
    assert p["visible"] >= 10
    assert len(p["poses"]) == 17


@pytest.mark.parametrize("s", SETS)
def test_next_move(results, s):
    _, climber, holds, pose = results[s]
    rec = recommend(pose["people"][0]["poses"], holds, None,
                    pose_size=(climber.shape[1], climber.shape[0]))
    assert rec["best"] is not None, rec.get("message")
    ids = {r["id"] for r in holds["rocks"]}
    assert rec["best"]["to"] in ids and rec["best"]["from"] in ids
    scores = [c["score"] for c in rec["candidates"]]
    assert scores == sorted(scores, reverse=True)


def test_next_move_handles_missing_limbs():
    """A hidden wrist ([0, 0]) must not hang or crash - the Lambda version could loop forever."""
    holds = {"image_width": 1000, "image_height": 1000, "track_chosen": 0, "tracks": [],
             "rocks": [{"id": i, "bbox": [x, y, 40, 40], "track": 0, "colour": [255, 0, 0]}
                       for i, (x, y) in enumerate([(400, 300), (600, 300), (420, 700), (580, 700), (500, 150)])]}
    poses = np.zeros((17, 2))
    poses[5], poses[6] = (450, 400), (550, 400)    # shoulders
    poses[11], poses[12] = (460, 550), (540, 550)  # hips
    poses[3], poses[4] = (480, 330), (520, 330)    # ears
    poses[10] = (600, 300)                          # right wrist; left wrist hidden
    poses[15], poses[16] = (420, 700), (580, 700)   # ankles
    rec = recommend(poses.tolist(), holds, 0)
    assert "message" in rec


def test_no_climber_is_graceful():
    holds = {"image_width": 100, "image_height": 100, "track_chosen": 0, "tracks": [], "rocks": []}
    rec = recommend(np.zeros((17, 2)).tolist(), holds, 0)
    assert rec["best"] is None


def test_wrong_route_is_flagged_not_guessed():
    """Holds far from every hand and foot: say so instead of inventing a move."""
    poses = np.zeros((17, 2))
    poses[5], poses[6] = (450, 400), (550, 400)    # shoulders
    poses[11], poses[12] = (460, 550), (540, 550)  # hips
    poses[3], poses[4] = (480, 330), (520, 330)    # ears
    poses[9], poses[10] = (400, 300), (600, 300)   # wrists
    poses[15], poses[16] = (420, 700), (580, 700)  # ankles
    far = [(100, 100), (900, 100), (100, 950), (900, 950), (150, 500)]  # a route on the far edges
    holds = {"image_width": 1000, "image_height": 1000, "track_chosen": 0, "tracks": [],
             "rocks": [{"id": i, "bbox": [x, y, 40, 40], "track": 0, "colour": [255, 0, 0]}
                       for i, (x, y) in enumerate(far)]}
    rec = recommend(poses.tolist(), holds, 0)
    assert rec.get("off_route") and rec["best"] is None
    # the same body on holds right under its hands and feet is fine
    near = [(400, 300), (600, 300), (420, 700), (580, 700), (500, 150), (650, 200)]
    holds["rocks"] = [{"id": i, "bbox": [x, y, 40, 40], "track": 0, "colour": [255, 0, 0]}
                      for i, (x, y) in enumerate(near)]
    assert not recommend(poses.tolist(), holds, 0).get("off_route")


def test_move_model_ranks_every_move():
    """The trained next-move model ranks all (limb, hold) moves and its shares sum to 1."""
    from types import SimpleNamespace as H
    from climbbeta import move_model
    if move_model.get_bundle() is None:
        pytest.skip("models/next_move.joblib not trained")
    holds = [H(id=i, x=x, y=y, size=8.0) for i, (x, y) in enumerate(
        [(40, 150), (90, 150), (50, 20), (80, 25), (60, 200), (100, 190), (30, 80)])]
    state = {"lh": holds[0], "rh": holds[1], "lf": holds[2], "rf": holds[3]}
    ranked = move_model.rank(state, holds, 170.0)
    assert len(ranked) == 4 * len(holds) - 4
    assert abs(sum(m["p"] for m in ranked) - 1) < 1e-6
    assert ranked[0]["p"] >= ranked[-1]["p"]


@pytest.mark.parametrize("s", SETS)
def test_likely_moves_in_app(results, s):
    _, climber, holds, pose = results[s]
    rec = recommend(pose["people"][0]["poses"], holds, None, top_k=3,
                    pose_size=(climber.shape[1], climber.shape[0]))
    if rec.get("off_route"):
        return
    ids = {r["id"] for r in holds["rocks"]}
    assert 1 <= len(rec["likely"]) <= 3
    assert all(m["to"] in ids and m["from"] in ids for m in rec["likely"])


def test_climber_is_picked_over_a_bystander():
    """The person whose hands and feet are on holds is the climber, not the clearest person."""
    from climbbeta.next_move import pick_climber
    rocks = [{"id": i, "bbox": [x, y, 30, 30], "track": 0}
             for i, (x, y) in enumerate([(400, 300), (600, 300), (420, 700), (580, 700)])]
    climber = np.zeros((17, 2))
    climber[[9, 10, 15, 16]] = [(400, 300), (600, 300), (420, 690), (580, 690)]   # wrists, ankles on holds
    climber[[13, 14]] = [(430, 600), (570, 600)]                                     # knees
    climber[[5, 6, 11, 12]] = [(450, 400), (550, 400), (460, 550), (540, 550)]
    bystander = climber + [900, 300]                                                 # same body, off the wall
    assert pick_climber([bystander.tolist(), climber.tolist()], rocks) == 1
