# Rock Climb Beta

**Live at [rockclimbbeta.ca](https://rockclimbbeta.ca)** (AWS Lambda + CloudFront, see [deploy/README.md](deploy/README.md)).

From a photo of a climbing wall to a suggested next move. Three models run in a row:

| Step | What it does | Model | Came from |
|---|---|---|---|
| 1. Find the holds | Outlines every hold in a photo of the **empty wall** and groups holds into routes by colour | YOLO26s-seg fine-tuned on ClimbInst (`models/hold_segmenter.pt`); the original detector is the fallback | [rockDetectionLambda](https://github.com/victorialu0515/rockDetectionLambda) + [ClimbInst](https://huggingface.co/datasets/ClimbVision/ClimbInst) |
| 2. Find the climber | Finds the climber, then 17 body keypoints | YOLOv6s + HRNet-W48/W32 (ONNX) | [HRNET](https://github.com/victorialu0515/HRNET) |
| 3. Rank the next move | Matches hands and feet to holds, then ranks every (limb, hold) move on the route | Gradient-boosted trees (`models/next_move.joblib`) trained on real climbs; replaces the poseScore Ridge model | [poseScore](https://github.com/victorialu0515/poseScore) + [The Way Up](https://zenodo.org/records/15196867) |

Pick an example (or upload a climber photo, plus an optional empty-wall photo). The page finds the route from
where the climber's hands and feet are (tap any hold to switch colour), shows which hold each hand and foot is on,
and outlines every hold on the route within reach. Hover or tap a hand or foot to see just its options. If the
climber isn't actually on the chosen route, it says so instead of guessing. Holds are grouped by colour name
(red, orange, ..., black, grey, white).

The top 3 likely moves are shown with how the model splits its belief between them, plus every hold in reach.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./scripts/setup_models.sh          # puts the HRNet / YOLOv6 ONNX files in models/
.venv/bin/python server.py         # then open http://localhost:8000
```

The first request for each example takes a few seconds while the models load. The server pre-computes
all the examples in the background on startup.

Tests: `.venv/bin/python -m pytest -q`

## Project layout

```
climbbeta/
  holds.py        step 1: YOLO hold outlines, colour inside each outline, routes by colour name
  pose.py         step 2: YOLOv6 person detector + HRNet keypoints
  next_move.py    step 3: limb-to-hold matching, reach, off-route check, ranking
  move_model.py   next-move model (trained on The Way Up) + its features
server.py         FastAPI: /api/holds, /api/pose, /api/next-move, serves web/
web/              index.html, style.css, app.js (SVG overlays drawn in image pixels)
examples/<wall>/  wall.jpg (empty wall, step 1) + climber-N.jpg (same camera spot, steps 2-3)
models/           hold_segmenter.pt, next_move.joblib, rock_detector.pt (fallback); *.onnx via setup script
tests/            end-to-end tests on every example set
archive/          the previous version of this repo
```

### Example sets

| Folder | Wall | Source |
|---|---|---|
| `willtopia-volume` | vertical wall with a big yellow volume | IMG_2264 (t=41 wall, t=19 / t=25 climber) |
| `yellow-slab` | grey slab, yellow route | IMG_2268 (t=0 wall, t=5 / t=6 climber) |
| `blue-triangles-front` | steep wall with blue triangle volumes | IMG_2270 (t=2 wall, t=10 climber) |
| `blue-triangles-side` | same wall, second climb and angle | IMG_2271 (t=3 wall, t=9 climber) |
| `autobelay` | tall auto-belay lane | `autobelay1 2.mov` (t=0 wall, t=108 and t=186.48 climber) |

To add a set, make a folder in `examples/` with a `wall.jpg` and one or more `climber-1.jpg`,
`climber-2.jpg`... shot from the same spot. It shows up on the page automatically. For a nicer name,
add it to `EXAMPLE_INFO` in `server.py`.

## Changes from the original Lambdas

- **Holds:** a new segmentation model (below) replaces the original box detector, which is kept as a
  fallback (`detect_holds(img, model="boxes")`). A hold's colour comes from the pixels inside its
  outline, and routes are grouped by colour name (red, orange, ..., black, grey, white) instead of 6-way
  RGB k-means, which mixed dark greens, reds and oranges.
- **Pose:** the person detector letterboxes its input instead of squashing it (tall phone video was missing
  climbers). The HRNet crop keeps a 3:4 aspect ratio, heatmap peaks get sub-pixel refinement, and the
  original YOLOv6 score/box mis-alignment is fixed.
- **Next move:** same matching and candidate rules and the same 22 features as `poseScore`. Search loops
  are bounded (the Lambda could loop forever when a limb had no hold), the hidden right hand gets the same
  search as the left, the route can be picked automatically, and the S3/DynamoDB calls are gone.
- **Ranking:** `pose_score.joblib` was trained on a heuristic target, not on real moves, and scored 0% on
  real climbs; it's replaced by the model trained on The Way Up (below).

## Hold model: trained on ClimbInst

The original `rock_detector.pt` was trained on a small set of our own photos and only outputs boxes.
`training/` fine-tunes a YOLO **segmentation** model on [ClimbInst](https://huggingface.co/datasets/ClimbVision/ClimbInst)
(1,509 wall photos, ~89k hold outlines, CC BY-NC-SA 4.0) and measures it against the old model on ClimbInst's
50 held-out test photos.

| File | What it does |
|---|---|
| `training/train_holds_colab.ipynb` | Upload to Google Colab (T4 GPU) and Run all (about 2 hours, checkpoints to Google Drive): download, convert, train, evaluate |
| `training/prepare_climbinst.py` | Labelme polygons → YOLO-seg labels + `data.yaml` |
| `training/train_holds.py` | Fine-tunes `yolo26s-seg` at 1024 px; re-running resumes from the last checkpoint (holds are small in full-wall photos) |
| `training/evaluate_holds.py` | Box/mask mAP for any number of models on the test split → `training/results.json` |
| `training/build_notebook.py` | Rebuilds the notebook from the scripts after you edit them |

On the 50 held-out ClimbInst test photos (3,433 holds) neither model trained on:

| Model | Precision | Recall | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 | CPU ms/photo |
|---|---|---|---|---|---|---|---|
| Original `rock_detector.pt` (640 px, boxes) | 0.84 | 0.74 | 0.81 | 0.53 | - | - | 22 |
| **New `hold_segmenter.pt` (1024 px, outlines)** | **0.92** | **0.90** | **0.95** | **0.82** | 0.93 | 0.62 | 222 |

It finds 90% of holds instead of 75%, and its boxes are far tighter. Trained for 21 of 30 epochs on a free
Colab T4 before the GPU quota ran out; the weights are the best epoch (19). To test locally:
`python training/prepare_climbinst.py --src data/ClimbInst --out data/climbinst-yolo` (only the `test/`
folder is needed, ~26 MB) then `python training/evaluate_holds.py --data data/climbinst-yolo/data.yaml
--model old=models/rock_detector.pt --model new=models/hold_segmenter.pt`.

Known misses: the big triangular volumes are counted as holds (ClimbInst labels them), and a person at the
edge of an "empty wall" photo can be mistaken for a hold.

The trained weights inherit the dataset's NonCommercial/ShareAlike terms.

## Next-move model: trained on real climbs

The original poseScore Ridge model was trained on a hand-written target, not on what climbers do. The new model
learns from [The Way Up](https://zenodo.org/records/15196867) (Maschek & Schedl, CVsports @ CVPR 2025, CC BY 4.0):
22 climbs by 10 climbers on two routes with every hand and foot placement labelled. Replaying each climb gives
**796 real moves**; for each one the model has to pick the move the climber actually made out of every
(limb, hold) pair on the route (~101 candidates), using only where the limbs are (so it works from one photo).

Cross-validated, so test climbs are never seen in training:

| Model | New climber: top-1 | top-3 | New route: top-1 | top-3 |
|---|---|---|---|---|
| Random | 1.9% | 3.6% | 1.9% | 3.6% |
| "Nearest hold above" rule | 6.2% | 25.4% | 6.2% | 25.4% |
| Original poseScore Ridge | 0.0% | 0.0% | 0.0% | 0.0% |
| Logistic regression | 29.5% | 61.7% | 16.7% | 51.3% |
| **Gradient-boosted trees (used)** | **58.5%** | **85.2%** | **32.5%** | **69.6%** |

"New route" trains on one route and tests on the other, which is the honest number for a wall the model has never
seen. Adding the climber's move history (what video would give) didn't help, so the photo-only model is used.
Caveats: only two routes on one wall, and in the app the starting position comes from pose + hold detection, which
adds its own errors. As a rough real-world check, frames every 0.5 s from the five example videos were run through
the whole app and each prediction was compared with the next hold change the pipeline saw a few seconds later:
the real move was in the top 3 about **34%** of the time (379 frames; chance is about 5-10%). That check is noisy
(limbs flicker between neighbouring holds), but it's well below the 70% on The Way Up: the full photo pipeline
and new walls are the hard part.

Dataset note: in most of the dataset's 4-point `bolt_holes.json` files the two top image points are listed
right-to-left while the wall coordinates go left-to-right, which mirrors the top edge (holds landed metres off the
wall). `training/wayup.py` re-pairs the points by position before computing the homography; afterwards every hold
lines up across all 22 videos to within ~1-2 cm.

```bash
python training/fetch_wayup_labels.py --out data/the-way-up   # ~19 MB of labels via HTTP range requests, no video
python training/train_next_move.py                            # prints the table above, saves models/next_move.joblib
```

## Credits and licences

- **ClimbInst** ([ClimbVision/ClimbInst](https://huggingface.co/datasets/ClimbVision/ClimbInst)), licensed
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The hold model
  `models/hold_segmenter.pt` was fine-tuned on it, so **`hold_segmenter.pt` is also released under
  CC BY-NC-SA 4.0: not for commercial use, and adaptations must be shared under the same licence.**
- **The Way Up** (Maschek & Schedl, CVsports @ CVPR 2025, [Zenodo 15196867](https://zenodo.org/records/15196867)),
  licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its hold-usage labels were used to train
  `models/next_move.joblib`. Changes: the labels were converted into move sequences, and the bolt-hole
  point order was corrected before computing wall coordinates (see above).
- **Ultralytics YOLO** ([ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)), licensed
  [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html), used for hold detection and segmentation.
- **HRNet** pose model and the original Lambdas: see [HRNET](https://github.com/victorialu0515/HRNET),
  [rockDetectionLambda](https://github.com/victorialu0515/rockDetectionLambda) and
  [poseScore](https://github.com/victorialu0515/poseScore).
- Example photos in `examples/` are frames from the author's own climbing videos: an empty-wall frame plus
  3-4 moments spread through each climb, picked as the frames where the whole climber is visible and every
  hand and foot sits on a detected hold.
