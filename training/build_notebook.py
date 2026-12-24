"""Regenerate train_holds_colab.ipynb from the scripts in this folder (so the notebook never drifts).

    python training/build_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def embed(name):
    return code(f"%%writefile {name}\n" + (HERE / name).read_text())


cells = [
    md("""
# Rock Climb Beta: train the hold segmentation model

Fine-tunes a YOLO **segmentation** model on [ClimbInst](https://huggingface.co/datasets/ClimbVision/ClimbInst)
(1,509 wall photos with hold outlines, CC BY-NC-SA 4.0) and compares it with the original `rock_detector.pt`
on the 50 held-out test photos.

**Before you start:** Runtime → Change runtime type → **T4 GPU**. Then Runtime → Run all.
Training takes about 2 hours. Checkpoints are saved to your Google Drive (`MyDrive/rock-climb-beta/`), so if Colab
disconnects or runs out of free GPU time, just come back later and Run all again: it picks up where it stopped.
"""),
    code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install ultralytics==8.4.231 huggingface_hub
"""),
    md("## 0. Save checkpoints to Google Drive (approve the pop-up)"),
    code("""
from google.colab import drive
drive.mount("/content/drive")
RUNS = "/content/drive/MyDrive/rock-climb-beta/runs"
BEST = f"{RUNS}/seg/weights/best.pt"
"""),
    md("## 1. The scripts (same as `training/` in the repo)"),
    embed("prepare_climbinst.py"),
    embed("train_holds.py"),
    embed("evaluate_holds.py"),
    md("## 2. Download ClimbInst (~4 GB) and convert to YOLO format"),
    code("""
from huggingface_hub import snapshot_download
snapshot_download("ClimbVision/ClimbInst", repo_type="dataset", local_dir="data/ClimbInst")
!python prepare_climbinst.py --src data/ClimbInst --out data/climbinst-yolo
"""),
    md("## 3. Train"),
    code("!python train_holds.py --data data/climbinst-yolo/data.yaml --project {RUNS}"),
    md("""
## 4. Compare with the original model

Upload `models/rock_detector.pt` from the repo when the file picker appears (skip to evaluate only the new model).
"""),
    code("""
import os
from google.colab import files
up = files.upload()  # pick models/rock_detector.pt
old = next(iter(up), None)
models = (f"--model old={old} " if old else "") + f"--model new={BEST}"
!python evaluate_holds.py --data data/climbinst-yolo/data.yaml {models}
"""),
    md("## 5. Look at a few test predictions"),
    code("""
from ultralytics import YOLO
from IPython.display import Image, display
import glob
model = YOLO(BEST)
for p in sorted(glob.glob("data/climbinst-yolo/images/test/*"))[:4]:
    r = model.predict(p, imgsz=1024, conf=0.35, verbose=False)[0]
    r.save(filename="pred.jpg")
    display(Image("pred.jpg", width=700))
"""),
    md("## 6. Download the results\nPut `hold_segmenter.pt` in the repo's `models/` folder and `results.json` in `training/`."),
    code("""
import shutil
shutil.copy(BEST, "hold_segmenter.pt")
files.download("hold_segmenter.pt")
files.download("results.json")
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
(HERE / "train_holds_colab.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote", HERE / "train_holds_colab.ipynb")
