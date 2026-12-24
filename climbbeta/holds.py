"""Step 1 - hold detection.

Default: a YOLO26s segmentation model fine-tuned on ClimbInst
(models/hold_segmenter.pt, see training/). It traces each hold's outline, and
the hold's colour comes from the pixels inside that outline. On the 50
held-out ClimbInst test photos it finds 90% of holds vs 75% for the original.

Fallback (if hold_segmenter.pt is missing, or model="boxes"): the original
rockDetectionLambda detector, where a 2-colour k-means inside the centre of each
box picks the dominant colour (YOLO's default 0.25 confidence, boxes). Holds are then grouped into routes by *named* colour
(red, orange, ..., black, grey, white) instead of the Lambda's 6-cluster RGB
k-means, which lumped dark greens, reds and oranges together. Outline tracing
is an optional extra (outlines=True) and is off by default.
"""
from __future__ import annotations

import threading

import cv2
import numpy as np

from . import MODELS_DIR

SEGMENTER = MODELS_DIR / "hold_segmenter.pt"
DETECTOR = MODELS_DIR / "rock_detector.pt"
_models: dict = {}
_lock = threading.Lock()


def default_model() -> str:
    return "outlines" if SEGMENTER.exists() else "boxes"


def get_model(kind: str = "boxes"):
    with _lock:
        if kind not in _models:
            from ultralytics import YOLO

            _models[kind] = YOLO(str(SEGMENTER if kind == "outlines" else DETECTOR))
    return _models[kind]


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


def _dominant(pixels: np.ndarray) -> list[float]:
    """RGB of the bigger of two k-means colour clusters (BGR pixels in)."""
    pixels = np.float32(pixels.reshape(-1, 3))
    if len(pixels) < 2:
        return [float(c) for c in pixels[0][::-1]] if len(pixels) else [128.0, 128.0, 128.0]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, labels, palette = cv2.kmeans(pixels, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    return [float(c) for c in palette[int(np.argmax(np.bincount(labels.flatten(), minlength=2)))][::-1]]


def _main_outline(mask: np.ndarray, image_hw) -> np.ndarray:
    """Outline of the largest blob in a model-resolution mask, in image pixels.

    Ultralytics' own polygons stitch every blob of a mask together, which draws
    lines between neighbouring holds; one hold = its biggest piece.
    """
    from ultralytics.utils import ops

    m = (mask > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros((0, 2), np.float32)
    c = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    return ops.scale_coords(m.shape, c, image_hw, normalize=False).astype(np.float32)


def _colour_in_polygon(image: np.ndarray, poly: np.ndarray) -> list[float]:
    """Dominant colour of the pixels inside a hold's outline (edges trimmed, they blend with the wall)."""
    x, y, w, h = cv2.boundingRect(poly.astype(np.int32))
    x, y = max(x, 0), max(y, 0)
    crop = image[y:y + h, x:x + w]
    if crop.size == 0:
        return [128.0, 128.0, 128.0]
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mask, [(poly - [x, y]).astype(np.int32)], 255)
    k = max(1, min(w, h) // 8)
    inner = cv2.erode(mask, np.ones((k, k), np.uint8))
    px = crop[inner > 0] if (inner > 0).sum() >= 20 else crop[mask > 0]
    if len(px) > 4000:  # plenty for a colour estimate
        px = px[np.random.default_rng(0).choice(len(px), 4000, replace=False)]
    return _dominant(px) if len(px) else [128.0, 128.0, 128.0]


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
    rgb = _dominant(core)

    outline = _outline_vs_wall(image, (x1, y1, x2, y2)) if want_outline else None
    return rgb, outline


# Route colours, in display order. Track id = index in this list.
COLOUR_NAMES = ["red", "orange", "yellow", "green", "teal", "blue", "purple", "pink", "black", "grey", "white"]
# Hue bands (HSV degrees) for coloured holds: (upper bound, name), checked in order.
_HUE_BANDS = [(10, "red"), (38, "orange"), (56, "yellow"), (165, "green"), (195, "teal"),
              (255, "blue"), (300, "purple"), (345, "pink"), (360, "red")]


def colour_name(rgb) -> str:
    """Name a hold colour the way route setters do.

    Greys have almost no chroma in LAB. Cream/white holds pick up a little warmth
    from gym lighting, so in the beige hue band a bit more chroma still counts as
    neutral. Everything else is named by hue, so a dark olive green stays green
    instead of being grouped with black or dark red.
    """
    px = np.uint8([[[min(max(v, 0), 255) for v in rgb]]])
    L, a, b = cv2.cvtColor(px, cv2.COLOR_RGB2LAB)[0, 0].astype(float)
    L, chroma = L * 100 / 255, float(np.hypot(a - 128, b - 128))
    hue = float(cv2.cvtColor(px, cv2.COLOR_RGB2HSV_FULL)[0, 0, 0]) * 360 / 256
    if chroma < 10 or (chroma < 17 and 20 <= hue < 60):
        return "black" if L < 32 else "white" if L > 70 else "grey"
    return next(name for upper, name in _HUE_BANDS if hue < upper)


def cluster_tracks(colours: list[list[float]]) -> list[int]:
    """Group holds into routes by named colour. Returns a track id per hold."""
    return [COLOUR_NAMES.index(colour_name(c)) for c in colours]


def detect_holds(image: np.ndarray, conf: float | None = None, outlines: bool = False,
                 imgsz: int | None = None, min_size: float = 0.0, model: str | None = None) -> dict:
    """Run the full step-1 pipeline on a BGR image.

    model: "outlines" (segmentation, default when trained) or "boxes" (original detector).
    Returns the same JSON shape the Lambda produced (so poseScore can consume
    it unchanged), plus an `outline` per hold and a `tracks` summary.
    """
    kind = model or default_model()
    seg = kind == "outlines"
    conf = conf if conf is not None else (0.35 if seg else 0.25)
    imgsz = imgsz or (1024 if seg else 640)
    result = get_model(kind).predict(image, conf=conf, imgsz=imgsz, verbose=False)[0]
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
    if seg and result.masks is not None:
        masks = result.masks.data.cpu().numpy()
        for i in keep:
            poly = _main_outline(masks[i], image.shape[:2])
            if len(poly) >= 3:
                eps = 0.004 * cv2.arcLength(poly.astype(np.float32), True)
                simple = cv2.approxPolyDP(poly.astype(np.float32), eps, True).reshape(-1, 2)
                colours.append(_colour_in_polygon(image, poly))
                polys.append([[float(x), float(y)] for x, y in simple] if len(simple) >= 3 else None)
            else:
                colours.append([128.0, 128.0, 128.0]); polys.append(None)
    else:
        for b in xyxy:
            rgb, poly = _dominant_colour_and_outline(image, b, outlines)
            colours.append(rgb)
            polys.append(poly)

    tracks = cluster_tracks(colours)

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
        track_summary.append({"track": t, "name": COLOUR_NAMES[t], "count": len(members), "colour": mean})
    track_summary.sort(key=lambda s: -s["count"])

    return {
        "model": kind,
        "image_width": int(image.shape[1]),
        "image_height": int(image.shape[0]),
        "track_chosen": track_summary[0]["track"] if track_summary else 0,
        "rocks": rocks,
        "tracks": track_summary,
    }
