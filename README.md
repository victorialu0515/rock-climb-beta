# Rock Climb Beta

From a photo of a climbing wall to a suggested next move. Three models run in a row, all locally:

| Step | What it does | Model | Came from |
|---|---|---|---|
| 1. Find the holds | Boxes every hold in a photo of the **empty wall**, traces its outline, groups holds into routes by colour | YOLO (`models/rock_detector.pt`) + k-means | [rockDetectionLambda](https://github.com/victorialu0515/rockDetectionLambda) |
| 2. Find the climber | Finds the climber, then 17 body keypoints | YOLOv6s + HRNet-W48/W32 (ONNX) | [HRNET](https://github.com/victorialu0515/HRNET) |
| 3. Score the next move | Matches hands and feet to holds, scores every reachable hold on the route, picks the best | Ridge regression (`models/pose_score.joblib`) | [poseScore](https://github.com/victorialu0515/poseScore) |

The page walks through the three steps with example photo sets and lets you upload your own.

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
  holds.py        step 1: YOLO holds, dominant colour, outline tracing, route clustering
  pose.py         step 2: YOLOv6 person detector + HRNet keypoints
  next_move.py    step 3: limb-to-hold matching, candidate moves, Ridge scoring
server.py         FastAPI: /api/holds, /api/pose, /api/next-move, serves web/
web/              index.html, style.css, app.js (SVG overlays drawn in image pixels)
examples/<wall>/  wall.jpg (empty wall, step 1) + climber-N.jpg (same camera spot, steps 2-3)
models/           rock_detector.pt, pose_score.joblib, *.onnx (git-ignored, see setup script)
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

- **Holds:** detection runs at 640 px, the size the model was trained at; larger sizes picked up screw
  holes. Specks are filtered out. Each hold gets an outline traced against the surrounding wall colour.
  Routes are clustered in LAB colour space with lightness down-weighted, so one route under different
  lighting stays one cluster.
- **Pose:** the person detector letterboxes its input instead of squashing it (tall phone video was missing
  climbers). The HRNet crop keeps a 3:4 aspect ratio, heatmap peaks get sub-pixel refinement, and the
  original YOLOv6 score/box mis-alignment is fixed.
- **Next move:** same matching and candidate rules and the same 22 features as `poseScore`. Search loops
  are bounded (the Lambda could loop forever when a limb had no hold), the hidden right hand gets the same
  search as the left, the route can be picked automatically, and the S3/DynamoDB calls are gone.
- **Caveat:** `pose_score.joblib` was trained on a heuristic target (reward upward progress, prefer about
  one body-length of reach), not on hand-labelled moves. It tends to favour big upward moves, often
  with the feet.

## Training the hold model (in progress)

The original `rock_detector.pt` was trained on a small set of our own photos and only outputs boxes.
`training/` fine-tunes a YOLO **segmentation** model on [ClimbInst](https://huggingface.co/datasets/ClimbVision/ClimbInst)
(1,509 wall photos, ~89k hold outlines, CC BY-NC-SA 4.0) and measures it against the old model on ClimbInst's
50 held-out test photos.

| File | What it does |
|---|---|
| `training/train_holds_colab.ipynb` | Upload to Google Colab (T4 GPU) and Run all (about 3 hours): download, convert, train, evaluate |
| `training/prepare_climbinst.py` | Labelme polygons → YOLO-seg labels + `data.yaml` |
| `training/train_holds.py` | Fine-tunes `yolo26s-seg` at 1024 px (holds are small in full-wall photos) |
| `training/evaluate_holds.py` | Box/mask mAP for any number of models on the test split → `training/results.json` |
| `training/build_notebook.py` | Rebuilds the notebook from the scripts after you edit them |

The trained weights inherit the dataset's NonCommercial/ShareAlike terms.
