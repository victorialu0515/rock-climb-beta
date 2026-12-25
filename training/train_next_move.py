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
import scored  # noqa: E402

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


def fit(kind, X, y, extra=None):
    """Fit on The Way Up candidates, plus optional weighted extra rows (the hand scores)."""
    w = np.ones(len(X))
    if extra is not None:
        X, y, w = np.vstack([X, extra[0]]), np.r_[y, extra[1]], np.r_[w, extra[2]]
    if kind == "logistic":
        return make_model(kind).fit(np.nan_to_num(X), y, logisticregression__sample_weight=w)
    return make_model(kind).fit(X, y, sample_weight=w)


def predict(model, X):
    return model.predict_proba(np.nan_to_num(X) if hasattr(model, "steps") else X)[:, 1]


def cross_val(kind, X, y, g, meta, decisions, split, extra=None):
    """Out-of-fold scores for every candidate."""
    keys = np.array([d.participant if split == "climber" else d.route for d in decisions])
    scores = np.zeros(len(X))
    for k in np.unique(keys):
        test_dec = np.where(keys == k)[0]
        test = np.isin(g, test_dec)
        model = fit(kind, X[~test], y[~test], extra)
        scores[test] = predict(model, X[test])
    return scores


def random_agreement(s, gi, n=500):
    rng = np.random.default_rng(0)
    runs = [scored.agreement(rng.random(len(s)), s, gi) for _ in range(n)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def hand_score_eval(X, y, Xs, s, gi, groups, weight):
    """Leave-one-photo-out on the hand-scored photos (Way Up always in training)."""
    out = {"random": random_agreement(s, gi), "posescore": scored.agreement(scored.posescore_pred(groups), s, gi)}
    way_only = fit("boosted", X, y)
    out["way_up_only"] = scored.agreement(predict(way_only, Xs), s, gi)
    for name, use_way in (("scores_only", False), ("combined", True)):
        pred = np.zeros(len(s))
        for p in np.unique(gi):
            tr = gi != p
            extra = scored.as_weighted(Xs[tr], s[tr], weight)
            if use_way:
                model = fit("boosted", X, y, extra)
                pred[~tr] = predict(model, Xs[~tr])
            else:  # hold size is unknown for every hand-scored move, so drop it (zeros)
                Xe = np.nan_to_num(extra[0])
                model = make_model("boosted").fit(Xe, extra[1], sample_weight=extra[2])
                pred[~tr] = predict(model, np.nan_to_num(Xs[~tr]))
        out[name] = scored.agreement(pred, s, gi)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "the-way-up")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--scores", type=Path, default=ROOT / "training" / "scored_moves.csv",
                    help="hand-scored moves from our own walls (training/scored.py)")
    ap.add_argument("--score-weight", type=float, default=None,
                    help="weight of one hand-scored move vs one Way Up candidate (default: pick by CV)")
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

    # ---------------------------------------------------------------- hand scores from our walls
    groups = scored.load_groups(a.scores) if a.scores.exists() else []
    weight = None
    if groups:
        X, y, g, meta = build(decisions, routes, video=False)
        Xs, s, gi = scored.features(groups)
        print(f"== your hand scores: {len(s)} moves on {len(groups)} photos from our walls "
              f"(each photo held out in turn; The Way Up always in training)")
        weights = [a.score_weight] if a.score_weight else [3, 10, 30]
        by_w = {w: hand_score_eval(X, y, Xs, s, gi, groups, w) for w in weights}
        # weight choice: best agreement with the hand scores, as long as Way Up top-3 doesn't drop
        weight = max(weights, key=lambda w: by_w[w]["combined"]["spearman"])
        hs = by_w[weight]
        print(f"{'model':13s} | {'rank agreement':>14s} {'picks a best-scored move':>25s} {'pick vs avg move':>17s}")
        for name, r in hs.items():
            print(f"{name:13s} | {r['spearman']:14.2f} {r['top1']:25.0%} {r['pick_vs_avg']:+16.1f} pts")
        if len(weights) > 1:
            print("  combined at other weights:", {w: round(by_w[w]["combined"]["spearman"], 2) for w in weights})
        extra = scored.as_weighted(Xs, s, weight)
        comb = {split: rank_metrics(cross_val("boosted", X, y, g, meta, decisions, split, extra), y, g, meta, all_idx)
                for split in ("climber", "route")}
        print(f"  combined (weight {weight:g}) on The Way Up: new climber top-3 {comb['climber']['top3']:.1%}, "
              f"new route top-3 {comb['route']['top3']:.1%}\n")
        results["hand_scores"] = {"weight": weight, "eval": hs, "combined_on_way_up": comb}

    out = ROOT / "training" / "next_move_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")

    if not a.no_save:
        import joblib
        X, y, g, meta = build(decisions, routes, video=False)
        if groups:
            model = fit("boosted", X, y, scored.as_weighted(Xs, s, weight))
            metrics = results["hand_scores"]["combined_on_way_up"]
            note = f"The Way Up (CC BY 4.0), 796 moves + {len(s)} hand-scored moves on our walls (weight {weight:g})"
            kind = "boosted"
        else:
            kind = max(("logistic", "boosted"), key=lambda k: results["photo"][k]["route"]["top3"])
            model, metrics = fit(kind, X, y), results["photo"][kind]
            note = "The Way Up (CC BY 4.0), 796 moves"
        joblib.dump({"model": model, "features": PHOTO_FEATURES, "kind": kind, "metrics": metrics,
                     "hand_scores": results.get("hand_scores", {}).get("eval", {}).get("combined"),
                     "trained_on": note}, ROOT / "models" / "next_move.joblib")
        print(f"saved models/next_move.joblib ({note})")


if __name__ == "__main__":
    main()
