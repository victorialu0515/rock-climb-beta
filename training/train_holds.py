"""Fine-tune a YOLO segmentation model on climbing holds.

    python training/train_holds.py --data data/climbinst-yolo/data.yaml

Holds are small in a full-wall photo, so we train at 1024 px instead of
YOLO's usual 640. On a free Colab T4 the defaults take roughly 2 hours.
The best weights end up at <project>/<name>/weights/best.pt.

Re-running the same command resumes from <project>/<name>/weights/last.pt if it
exists (pass --fresh to start over), so a Colab disconnect only costs the
current epoch when <project> is on Google Drive.

Batch size is fixed at 4: AutoBatch picks 8 on a T4, but photos with 300+ holds
spike memory in the mask loss and crash mid-epoch with CUDA out-of-memory.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

# Must be set before torch touches the GPU: reduces fragmentation-driven OOMs.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo26s-seg.pt", help="starting weights (COCO-pretrained)")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--name", default="seg")
    ap.add_argument("--project", default="runs/holds")
    ap.add_argument("--device", default=None)
    ap.add_argument("--fresh", action="store_true", help="ignore an existing last.pt and start over")
    a = ap.parse_args()

    from ultralytics import YOLO

    run_dir = Path(a.project).resolve() / a.name
    last, best = run_dir / "weights" / "last.pt", run_dir / "weights" / "best.pt"
    if last.exists() and not a.fresh:
        print(f"resuming from {last}")
        try:
            YOLO(str(last)).train(resume=True)
        except Exception as e:  # e.g. the run already finished: nothing left to resume
            print(f"not resuming ({e}); evaluating what's there")
        return evaluate(str(best), a.data, a.imgsz)

    model = YOLO(a.model)
    model.train(
        data=a.data,
        imgsz=a.imgsz,
        epochs=a.epochs,
        batch=a.batch,
        patience=20,
        # absolute path, or ultralytics nests it under runs/segment/
        project=str(Path(a.project).resolve()),
        name=a.name,
        exist_ok=True,
        device=a.device,
        single_cls=True,
        # walls are photographed upright: no vertical flips, mild rotation only;
        # keep colour augmentation light because hold colour is how routes are grouped
        flipud=0.0,
        fliplr=0.5,
        degrees=5.0,
        hsv_h=0.0,
        hsv_s=0.3,
        hsv_v=0.3,
        close_mosaic=10,
        plots=True,
    )
    evaluate(str(best), a.data, a.imgsz)


def evaluate(weights: str, data: str, imgsz: int) -> None:
    from ultralytics import YOLO

    metrics = YOLO(weights).val(data=data, split="test", imgsz=imgsz)
    print(f"test box mAP50 {metrics.box.map50:.3f}  mAP50-95 {metrics.box.map:.3f}")
    print(f"test mask mAP50 {metrics.seg.map50:.3f}  mAP50-95 {metrics.seg.map:.3f}")


if __name__ == "__main__":
    main()
