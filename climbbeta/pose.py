"""Step 2 - human pose estimation (ported from victorialu0515/HRNET).

YOLOv6 (ONNX) finds the climber, then HRNet (ONNX, COCO 17 keypoints) runs on
a crop around them. Changes from the Lambda version:
  * the crop is expanded to HRNet's 3:4 aspect ratio instead of being stretched,
  * heatmap peaks get the standard quarter-pixel refinement,
  * the YOLOv6 score filter is fixed (scores and boxes were filtered with
    different masks, which could mis-align them),
  * each keypoint keeps its confidence; low-confidence ones become None
    (poseScore treats missing limbs as [0, 0], see next_move.py).
"""
from __future__ import annotations

import threading

import cv2
import numpy as np
import onnxruntime as ort

from . import MODELS_DIR

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

SKELETON = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12],
            [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9],
            [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4],
            [3, 5], [4, 6]]

PERSON_MODEL = "person_detector_yolov6s.onnx"
HRNET_MODELS = {
    "w48": "hrnet_coco_w48_384x288.onnx",   # the model the HRNET Lambda used
    "w32": "hrnet_coco_w32_256x192.onnx",   # ~2x faster, less accurate (not in the Docker image)
}

_sessions: dict[str, ort.InferenceSession] = {}
_lock = threading.Lock()


def _session(filename: str) -> ort.InferenceSession:
    with _lock:
        if filename not in _sessions:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            _sessions[filename] = ort.InferenceSession(
                str(MODELS_DIR / filename), opts, providers=["CPUExecutionProvider"])
        return _sessions[filename]


# --------------------------------------------------------------------------
# Person detector (YOLOv6s, COCO class 0 = person)
# --------------------------------------------------------------------------

def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> list[int]:
    order = np.argsort(scores)[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_o = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / (area_i + area_o - inter + 1e-9)
        order = order[1:][iou < iou_thres]
    return keep


def detect_people(image: np.ndarray, conf: float = 0.4, iou: float = 0.5):
    """Return [(x1, y1, x2, y2, score), ...] for each person, best first."""
    sess = _session(PERSON_MODEL)
    inp = sess.get_inputs()[0]
    in_h, in_w = inp.shape[2], inp.shape[3]
    h, w = image.shape[:2]

    # Letterbox (keep aspect ratio) - squashing tall phone video into a square
    # made climbers too thin for YOLO to recognise.
    r = min(in_w / w, in_h / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    px, py = (in_w - nw) // 2, (in_h - nh) // 2
    canvas = np.full((in_h, in_w, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(image, (nw, nh))
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    pred = np.squeeze(sess.run(None, {inp.name: tensor})[0])  # (8400, 85)

    obj = pred[:, 4]
    person = pred[:, 5] * obj
    keep = person > conf
    pred, scores = pred[keep], person[keep]
    if len(scores) == 0:
        return []

    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([(cx - bw / 2 - px) / r, (cy - bh / 2 - py) / r,
                      (cx + bw / 2 - px) / r, (cy + bh / 2 - py) / r], axis=1)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    idx = _nms(boxes, scores, iou)
    return [(*boxes[i].tolist(), float(scores[i])) for i in idx]


# --------------------------------------------------------------------------
# HRNet keypoints
# --------------------------------------------------------------------------

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _hrnet_on_box(image: np.ndarray, box, model: str):
    sess = _session(HRNET_MODELS[model])
    inp = sess.get_inputs()[0]
    in_h, in_w = inp.shape[2], inp.shape[3]
    img_h, img_w = image.shape[:2]

    # Enlarge the box by 15% and pad to the model's aspect ratio (w/h = 0.75).
    x1, y1, x2, y2 = box[:4]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = (x2 - x1) * 1.15, (y2 - y1) * 1.15
    aspect = in_w / in_h
    if bw / bh > aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect

    # Affine-warp the (possibly out-of-image) box straight into the model input.
    scale_x, scale_y = in_w / bw, in_h / bh
    M = np.array([[scale_x, 0, -(cx - bw / 2) * scale_x],
                  [0, scale_y, -(cy - bh / 2) * scale_y]], np.float32)
    crop = cv2.warpAffine(image, M, (in_w, in_h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = ((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None].astype(np.float32)

    heatmaps = sess.run(None, {inp.name: tensor})[0][0]  # (17, Hm, Wm)
    n, hm_h, hm_w = heatmaps.shape
    keypoints = []
    for k in range(n):
        hm = heatmaps[k]
        idx = int(np.argmax(hm))
        py, px = divmod(idx, hm_w)
        conf = float(hm[py, px])
        fx, fy = float(px), float(py)
        # quarter-offset refinement toward the higher neighbour
        if 0 < px < hm_w - 1:
            fx += 0.25 * np.sign(hm[py, px + 1] - hm[py, px - 1])
        if 0 < py < hm_h - 1:
            fy += 0.25 * np.sign(hm[py + 1, px] - hm[py - 1, px])
        # heatmap -> model input -> original image
        ix = (fx + 0.5) * in_w / hm_w - 0.5
        iy = (fy + 0.5) * in_h / hm_h - 0.5
        ox = ix / scale_x + (cx - bw / 2)
        oy = iy / scale_y + (cy - bh / 2)
        ox = float(np.clip(ox, 0, img_w - 1))
        oy = float(np.clip(oy, 0, img_h - 1))
        keypoints.append([ox, oy, conf])
    return keypoints


def estimate_pose(image: np.ndarray, model: str = "w48", kp_conf: float = 0.3,
                  max_people: int = 1, person_conf: float = 0.25) -> dict:
    """Run step 2 on a BGR image.

    Returns {"people": [{"box": [...], "score": s, "keypoints": [[x, y, c] | None]*17,
    "poses": [[x, y]]*17}]} where `poses` is in the [0, 0]-for-missing format that
    the poseScore Lambda expects.
    """
    people = detect_people(image, conf=person_conf)
    if not people:
        # Fall back to the whole frame, which is what the original Lambda did.
        h, w = image.shape[:2]
        people = [(0.0, 0.0, float(w), float(h), 0.0)]

    out = []
    for box in people[:max_people]:
        kps = _hrnet_on_box(image, box, model)
        keypoints = [kp if kp[2] >= kp_conf else None for kp in kps]
        poses = [[kp[0], kp[1]] if kp is not None else [0.0, 0.0] for kp in keypoints]
        visible = sum(kp is not None for kp in keypoints)
        out.append({
            "box": [float(v) for v in box[:4]],
            "score": float(box[4]),
            "keypoints": keypoints,
            "poses": poses,
            "visible": visible,
        })
    # A full-frame fallback with almost nothing visible means "no climber".
    out = [p for p in out if p["score"] > 0 or p["visible"] >= 8]
    return {
        "image_width": int(image.shape[1]),
        "image_height": int(image.shape[0]),
        "keypoint_names": KEYPOINT_NAMES,
        "skeleton": SKELETON,
        "people": out,
    }
