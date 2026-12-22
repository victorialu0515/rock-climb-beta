"""Compare hold detectors on the held-out ClimbInst test split (50 photos the models never saw).

    python training/evaluate_holds.py --data data/climbinst-yolo/data.yaml \
        --model old=models/rock_detector.pt --model new=runs/holds/seg/weights/best.pt

Detection-only models (like the original rock_detector.pt) get box metrics;
segmentation models get box + mask metrics. Results print as a Markdown table
and are saved to training/results.json, ready for the README.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def evaluate(path: str, data: str, imgsz: int, conf: float) -> dict:
    from ultralytics import YOLO

    model = YOLO(path)
    m = model.val(data=data, split="test", imgsz=imgsz, conf=conf, single_cls=True, plots=False, verbose=False)
    out = {
        "task": model.task,
        "box_precision": float(m.box.mp),
        "box_recall": float(m.box.mr),
        "box_map50": float(m.box.map50),
        "box_map50_95": float(m.box.map),
        "ms_per_image": float(sum(m.speed.values())),
    }
    if model.task == "segment":
        out.update(mask_map50=float(m.seg.map50), mask_map50_95=float(m.seg.map))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", action="append", required=True, help="name=path/to/weights.pt (repeatable)")
    ap.add_argument("--imgsz", type=int, nargs="*", default=None,
                    help="one size per model (default: 640 for detect models, 1024 for segment models)")
    ap.add_argument("--conf", type=float, default=0.001, help="low conf = standard mAP evaluation")
    ap.add_argument("--out", default=str(Path(__file__).with_name("results.json")))
    a = ap.parse_args()

    from ultralytics import YOLO

    results = {}
    for i, spec in enumerate(a.model):
        name, path = spec.split("=", 1)
        if a.imgsz:
            size = a.imgsz[i] if i < len(a.imgsz) else a.imgsz[-1]
        else:
            size = 1024 if YOLO(path).task == "segment" else 640
        print(f"evaluating {name} ({path}) at {size}px ...")
        results[name] = {"weights": path, "imgsz": size, **evaluate(path, a.data, size, a.conf)}

    Path(a.out).write_text(json.dumps(results, indent=2))
    fmt = lambda v: "-" if v is None else f"{v:.3f}"
    print("\n| model | precision | recall | box mAP50 | box mAP50-95 | mask mAP50 | mask mAP50-95 | ms/img |")
    print("|---|---|---|---|---|---|---|---|")
    for name, r in results.items():
        print(f"| {name} | {fmt(r['box_precision'])} | {fmt(r['box_recall'])} | {fmt(r['box_map50'])} | "
              f"{fmt(r['box_map50_95'])} | {fmt(r.get('mask_map50'))} | {fmt(r.get('mask_map50_95'))} | "
              f"{r['ms_per_image']:.0f} |")
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
