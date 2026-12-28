"""Build web/game/holds.json: simplified hold outlines (no photos) from ClimbInst annotations.

Run: .venv/bin/python scripts/make_dyno_holds.py
"""
import glob
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data/ClimbInst/test/annotations/*.json")
OUT = os.path.join(ROOT, "web/game/holds.json")
PER_CLASS = 80

feats = []
for f in sorted(glob.glob(SRC)):
    d = json.load(open(f))
    img_area = d["imageWidth"] * d["imageHeight"]
    for s in d["shapes"]:
        pts = np.array(s["points"], np.float32)
        if len(pts) < 5:
            continue
        area = cv2.contourArea(pts)
        hull = cv2.contourArea(cv2.convexHull(pts))
        (_, _), (w, h), _ = cv2.minAreaRect(pts)
        if area / img_area < 0.0003 or min(w, h) < 4 or hull <= 0:
            continue
        per = cv2.arcLength(pts, True)
        feats.append(dict(pts=pts, rel=area / img_area, aspect=min(w, h) / max(w, h),
                          solid=area / hull, round=4 * np.pi * area / per ** 2))


def simplify(pts):
    peri = cv2.arcLength(pts, True)
    eps = 0.01 * peri
    ap = cv2.approxPolyDP(pts, eps, True)[:, 0]
    while len(ap) > 16:
        eps *= 1.25
        ap = cv2.approxPolyDP(pts, eps, True)[:, 0]
    while len(ap) < 8 and eps > 0.05:
        eps *= 0.7
        ap = cv2.approxPolyDP(pts, eps, True)[:, 0]
    if len(ap) < 8:
        ap = pts[np.linspace(0, len(pts) - 1, 8).astype(int)]
    c = ap - ap.mean(0)
    c = c / max(np.ptp(c[:, 0]), np.ptp(c[:, 1]))  # longest side = 1, aspect kept
    c = c - (c.min(0) + c.max(0)) / 2
    return [[round(float(x), 3), round(float(y), 3)] for x, y in c]


rel = np.array([f["rel"] for f in feats])
q = lambda p: float(np.quantile(rel, p))
big, small = q(0.7), q(0.35)
classes = {"jug": [], "edge": [], "crimp": [], "sloper": []}
for f in feats:
    if f["solid"] < 0.8:
        continue
    if f["rel"] >= big and f["aspect"] > 0.6 and f["round"] > 0.7:
        k = "jug"
    elif f["aspect"] < 0.4 and f["rel"] >= small * 0.6:
        k = "edge"
    elif f["rel"] >= big * 0.6 and 0.4 <= f["aspect"] <= 0.7 and f["round"] > 0.6:
        k = "sloper"
    elif f["rel"] <= small and f["aspect"] >= 0.3:
        k = "crimp"
    else:
        continue
    classes[k].append(f)

rng = np.random.default_rng(1)
out = {}
for k, v in classes.items():
    print(k, len(v))
    idx = rng.permutation(len(v))[:PER_CLASS]
    out[k] = [simplify(v[i]["pts"]) for i in idx]
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump({"source": "ClimbInst (CC BY-NC-SA 4.0)", "classes": out}, open(OUT, "w"), separators=(",", ":"))
print({k: len(v) for k, v in out.items()}, os.path.getsize(OUT), "bytes")
