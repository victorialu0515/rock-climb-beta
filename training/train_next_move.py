"""Train and evaluate a next-move model on real climbs (The Way Up).

    python training/train_next_move.py            # evaluate, then save models/next_move.joblib

Task: given where the four limbs are, pick the move the climber actually made
out of every (limb, hold) pair on the route (~85-120 candidates per decision).

Evaluation is cross-validated so no test climb is ever seen in training:
  * leave-one-climber-out: train on 9 climbers, test on the 10th (same 2 routes)
  * leave-one-route-out:   train on green, test on orange and vice versa (unseen route)
Metrics: top-1 / top-3 accuracy for the exact move, plus how often the right
limb and the right hold are picked.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from wayup import LIMBS, PHOTO_FEATURES, VIDEO_FEATURES, candidates, load_decisions  # noqa: E402

ROOT = Path(__file__).parent.parent


def build(decisions, routes, video: bool):
    """Candidate table: X, y, decision index, and per-candidate (limb, hold)."""
    feats = VIDEO_FEATURES if video else PHOTO_FEATURES
    X, y, g, meta = [], [], [], []
    for i, d in enumerate(decisions):
        for limb, hid, f, ans in candidates(d, routes[(d.climb, d.route)], video):
            X.append([f[k] for k in feats]); y.append(int(ans)); g.append(i); meta.append((limb, hid))
    return np.array(X), np.array(y), np.array(g), meta


def rank_metrics(scores, y, g, meta, idx):
    """Top-k metrics over the decisions in idx (scores aligned with candidates)."""
    top1 = top3 = limb_ok = n = 0
    for i in idx:
        m = np.where(g == i)[0]
        order = m[np.argsort(-scores[m])]
        ans = m[y[m] == 1][0]
        rank = int(np.where(order == ans)[0][0])
        top1 += rank == 0; top3 += rank < 3
        limb_ok += meta[order[0]][0] == meta[ans][0]
        n += 1
    return {"top1": top1 / n, "top3": top3 / n, "limb": limb_ok / n, "n": n}


def baseline_scores(name, decisions, routes, X, g, meta, feats):
    col = {k: j for j, k in enumerate(feats)}
    if name == "random":
        return np.random.default_rng(0).random(len(X))
    if name == "nearest_up":
        # move whichever limb can reach the closest hold that's higher than where it is now
        return np.where(X[:, col["up"]] > 0, -X[:, col["dist"]], -10 - X[:, col["dist"]])
    if name == "posescore":
        # the original poseScore Ridge model, fed the same states (cm, y flipped to its y-down convention)
        import joblib
        from climbbeta.next_move import _features
        model = joblib.load(ROOT / "models" / "pose_score.joblib")
        names = {"lh": "left_hand", "rh": "right_hand", "lf": "left_foot", "rf": "right_foot"}
        rows = []
        for (limb, hid), i in zip(meta, g):
            d = decisions[i]
            cur = {names[l]: (h.x, -h.y) for l, h in d.state.items()}
            t = routes[(d.climb, d.route)][hid]
            nxt = dict(cur); nxt[names[limb]] = (t.x, -t.y)
            centre = (np.mean([v[0] for v in cur.values()]), np.mean([v[1] for v in cur.values()]))
            rows.append(_features(cur, nxt, centre, d.height))
        import pandas as pd
        return model.predict(pd.DataFrame(rows)[list(model.feature_names_in_)])
    raise ValueError(name)


def make_model(kind):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def cross_val(kind, X, y, g, meta, decisions, split):
    """Out-of-fold scores for every candidate."""
    keys = np.array([d.participant if split == "climber" else d.route for d in decisions])
    scores = np.zeros(len(X))
    for k in np.unique(keys):
        test_dec = np.where(keys == k)[0]
        test = np.isin(g, test_dec)
        model = make_model(kind).fit(X[~test], y[~test])
        scores[test] = model.predict_proba(X[test])[:, 1]
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "the-way-up")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()

    decisions, routes = load_decisions(a.data)
    print(f"{len(decisions)} moves from {len({d.climb + d.route for d in decisions})} climbs\n")
    results = {}
    all_idx = np.arange(len(decisions))

    for video in (False, True):
        feats = VIDEO_FEATURES if video else PHOTO_FEATURES
        X, y, g, meta = build(decisions, routes, video)
        setting = "video (knows move history)" if video else "photo (position only)"
        rows = {}
        if not video:
            for b in ("random", "nearest_up", "posescore"):
                s = baseline_scores(b, decisions, routes, X, g, meta, feats)
                rows[b] = {"climber": rank_metrics(s, y, g, meta, all_idx)}
                rows[b]["route"] = rows[b]["climber"]  # baselines aren't trained, so both splits match
        for kind in ("logistic", "boosted"):
            rows[kind] = {split: rank_metrics(cross_val(kind, X, y, g, meta, decisions, split), y, g, meta, all_idx)
                          for split in ("climber", "route")}
        results["video" if video else "photo"] = rows

        print(f"== {setting}: {len(X) / len(decisions):.0f} candidate moves per decision")
        print(f"{'model':12s} | {'new climber: top-1':>18s} {'top-3':>6s} {'limb':>6s} | {'new route: top-1':>16s} {'top-3':>6s} {'limb':>6s}")
        for name, r in rows.items():
            c, rt = r["climber"], r["route"]
            print(f"{name:12s} | {c['top1']:18.1%} {c['top3']:6.1%} {c['limb']:6.1%} | "
                  f"{rt['top1']:16.1%} {rt['top3']:6.1%} {rt['limb']:6.1%}")
        print()

    out = ROOT / "training" / "next_move_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")

    if not a.no_save:
        import joblib
        X, y, g, meta = build(decisions, routes, video=False)
        best = max(("logistic", "boosted"), key=lambda k: results["photo"][k]["route"]["top3"])
        model = make_model(best).fit(X, y)
        joblib.dump({"model": model, "features": PHOTO_FEATURES, "kind": best,
                     "metrics": results["photo"][best], "trained_on": "The Way Up (CC BY 4.0), 796 moves"},
                    ROOT / "models" / "next_move.joblib")
        print(f"saved models/next_move.joblib ({best})")


if __name__ == "__main__":
    main()
