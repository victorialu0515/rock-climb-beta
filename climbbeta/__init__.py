"""Rock Climb Beta: hold detection -> pose estimation -> next-move scoring.

Combines three earlier projects into one local pipeline:
  * rockDetectionLambda  -> climbbeta.holds     (YOLO hold detector + colour/route clustering)
  * HRNET                -> climbbeta.pose      (YOLOv6 person detector + HRNet keypoints)
  * poseScore            -> climbbeta.next_move (limb-to-hold matching + Ridge move scorer)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
EXAMPLES_DIR = ROOT / "examples"
