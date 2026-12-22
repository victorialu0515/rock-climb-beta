"""Step 1 - hold detection (ported from victorialu0515/rockDetectionLambda).

YOLO finds every hold, a 2-colour k-means inside each box picks the hold's
dominant colour, and k-means over those colours groups holds into routes
("tracks"). Defaults match the original Lambda exactly (YOLO's default 0.25
confidence, boxes, RGB clustering). Outline tracing is an optional extra
(outlines=True) and is off by default.
"""
from __future__ import annotations

import threading

import cv2
import numpy as np
from sklearn.cluster import KMeans

from . import MODELS_DIR

_model = None
_lock = threading.Lock()


def get_model():
    global _model
    with _lock:
        if _model is None:
            from ultralytics import YOLO

            _model = YOLO(str(MODELS_DIR / "rock_detector.pt"))
    return _model


def _outline_vs_wall(image: np.ndarray, box) -> list | None:
    """Trace a hold's outline as "the blob in the box that doesn't look like the wall".

    The wall colour is estimated from a thin ring just outside the box, so this
    works for multi-tone holds and volumes where a single hold colour fails.
    """
    h_img, w_img = image.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return None
    pad = int(max(bw, bh) * 0.15) + 2
    ex1, ey1 = max(x1 - pad, 0), max(y1 - pad, 0)
    ex2, ey2 = min(x2 + pad, w_img), min(y2 + pad, h_img)
    region = image[ey1:ey2, ex1:ex2]
    # work at <=96px for speed
    scale = min(1.0, 96.0 / max(region.shape[:2]))
    small = cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else region
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    sh, sw = lab.shape[:2]
    ix1, iy1 = int((x1 - ex1) * scale), int((y1 - ey1) * scale)
    ix2, iy2 = int((x2 - ex1) * scale), int((y2 - ey1) * scale)
    ring = np.ones((sh, sw), bool)
    ring[iy1:iy2, ix1:ix2] = False
    bg = lab[ring]
    if len(bg) < 10:
        return None
    k = 3 if len(bg) >= 30 else 1
    if k > 1:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, _, centers = cv2.kmeans(bg, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    else:
        centers = bg.mean(axis=0, keepdims=True)
    dist = np.min(np.linalg.norm(lab[:, :, None, :] - centers[None, None], axis=3), axis=2)
    inner = dist[iy1:iy2, ix1:ix2]
    if inner.size == 0:
        return None
    d8 = np.clip(inner * 3, 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(thr, 36)  # LAB distance ~12
    mask = (d8 > thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    box_area = (ix2 - ix1) * (iy2 - iy1)
    if not (0.25 * box_area < area < 0.97 * box_area):
        return None
    c = cv2.approxPolyDP(c, 0.012 * cv2.arcLength(c, True), True)
    if len(c) < 4:
        return None
    return [[float(p[0][0] / scale + x1), float(p[0][1] / scale + y1)] for p in c]


def _dominant_colour_and_outline(image: np.ndarray, box_xyxy, want_outline: bool):
    """Return (rgb colour, outline polygon or None) for one hold."""
    h_img, w_img = image.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    x1, y1 = max(int(x1), 0), max(int(y1), 0)
    x2, y2 = min(int(x2), w_img), min(int(y2), h_img)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return [128.0, 128.0, 128.0], None

    # Colour from the central 2/3 of the box, like the original getColour().
    ch, cw = crop.shape[:2]
    core = crop[ch // 6: ch - ch // 6 or ch, cw // 6: cw - cw // 6 or cw]
    if core.size == 0:
        core = crop
    pixels = np.float32(core.reshape(-1, 3))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    if len(pixels) >= 2:
        _, labels, palette = cv2.kmeans(pixels, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        counts = np.bincount(labels.flatten(), minlength=2)
        dominant_bgr = palette[int(np.argmax(counts))]
    else:
        dominant_bgr = pixels[0]
    rgb = [float(c) for c in dominant_bgr[::-1]]

    outline = _outline_vs_wall(image, (x1, y1, x2, y2)) if want_outline else None
    return rgb, outline


def cluster_tracks(colours: list[list[float]], num_tracks: int) -> list[int]:
    """Group holds into routes by colour: k-means on RGB, as in the original Lambda."""
    n = len(colours)
    if n == 0:
        return []
    k = max(1, min(num_tracks, n))
    if k == 1:
        return [0] * n
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(np.float32(colours))
    return [int(t) for t in km.labels_]


def detect_holds(image: np.ndarray, num_tracks: int = 6, conf: float = 0.25,
                 outlines: bool = False, imgsz: int = 640, min_size: float = 0.0) -> dict:
    """Run the full step-1 pipeline on a BGR image.

    Returns the same JSON shape the Lambda produced (so poseScore can consume
    it unchanged), plus an `outline` per hold and a `tracks` summary.
    """
    model = get_model()
    result = model.predict(image, conf=conf, imgsz=imgsz, verbose=False)[0]
    boxes = result.boxes
    xywh = boxes.xywh.cpu().numpy().tolist() if len(boxes) else []
    xyxy = boxes.xyxy.cpu().numpy().tolist() if len(boxes) else []
    scores = boxes.conf.cpu().numpy().tolist() if len(boxes) else []

    # Optional: drop specks (screw holes, chalk marks) under min_size * image width. Off by default.
    min_px = min_size * image.shape[1]
    keep = [i for i, b in enumerate(xywh) if max(b[2], b[3]) >= min_px]
    xywh = [xywh[i] for i in keep]
    xyxy = [xyxy[i] for i in keep]
    scores = [scores[i] for i in keep]

    colours, polys = [], []
    for b in xyxy:
        rgb, poly = _dominant_colour_and_outline(image, b, outlines)
        colours.append(rgb)
        polys.append(poly)

    tracks = cluster_tracks(colours, num_tracks)

    rocks = [
        {
            "id": i,
            "bbox": [float(v) for v in xywh[i]],  # centre-x, centre-y, w, h (Lambda format)
            "colour": colours[i],
            "track": tracks[i],
            "score": float(scores[i]),
            "outline": polys[i],
        }
        for i in range(len(xywh))
    ]

    track_summary = []
    for t in sorted(set(tracks)):
        members = [r for r in rocks if r["track"] == t]
        mean = np.mean([m["colour"] for m in members], axis=0).tolist()
        track_summary.append({"track": t, "count": len(members), "colour": mean})
    track_summary.sort(key=lambda s: -s["count"])

    return {
        "image_width": int(image.shape[1]),
        "image_height": int(image.shape[0]),
        "track_chosen": track_summary[0]["track"] if track_summary else 0,
        "rocks": rocks,
        "tracks": track_summary,
    }
