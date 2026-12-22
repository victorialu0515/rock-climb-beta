#!/usr/bin/env bash
# Puts the ONNX models the server needs into models/.
# rock_detector.pt and pose_score.joblib are small and live in the repo.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models

need=(hrnet_coco_w48_384x288.onnx hrnet_coco_w32_256x192.onnx person_detector_yolov6s.onnx)
# Local copies from the original HRNET / humanPoseEstimation projects, if present.
src_dirs=("$HOME/PycharmProjects/humanPoseEstimation/models" "$HOME/PycharmProjects/HRNET/models")

for f in "${need[@]}"; do
  [ -f "models/$f" ] && { echo "ok      models/$f"; continue; }
  src_name="$f"; [ "$f" = person_detector_yolov6s.onnx ] && src_name=yolov6s.onnx
  for d in "${src_dirs[@]}"; do
    if [ -f "$d/$src_name" ]; then cp "$d/$src_name" "models/$f"; echo "copied  models/$f  <- $d"; break; fi
  done
  [ -f "models/$f" ] || echo "MISSING models/$f"
done

cat <<'MSG'

If anything is MISSING, download it by hand:
  HRNet COCO (w48 384x288, w32 256x192): https://github.com/PINTO0309/PINTO_model_zoo/tree/main/271_HRNet
  YOLOv6s ONNX (save as person_detector_yolov6s.onnx):
      https://colab.research.google.com/drive/1pke1ffMeI2dXkIAbzp6IHWdQ0u8S6I0n
MSG
