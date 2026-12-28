"""Rock Climb Beta - local server.

    .venv/bin/python server.py        # then open http://localhost:8000

Serves the web page and runs all three models locally:
  POST /api/holds      step 1  wall photo   -> holds + routes
  POST /api/pose       step 2  climber photo -> 17 keypoints
  POST /api/next-move  step 3  holds + pose  -> ranked next moves
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import warnings
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from climbbeta import EXAMPLES_DIR, ROOT
from climbbeta.holds import detect_holds
from climbbeta.next_move import recommend
from climbbeta.pose import estimate_pose

warnings.filterwarnings("ignore")
log = logging.getLogger("climbbeta")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

MAX_SIDE = 1920  # uploads are downscaled to this before inference
WEB_DIR = ROOT / "web"

# Display names + blurbs for the example sets (folder name -> info).
EXAMPLE_INFO = {
    "willtopia-volume": ("Willtopia wall", "Vertical wall with a big yellow volume"),
    "blue-triangles-front": ("Blue triangles (front)", "Steep wall with blue triangle volumes"),
    "blue-triangles-side": ("Blue triangles (side)", "Same wall, second climb and angle"),
    "autobelay": ("Auto-belay", "Tall auto-belay lane"),
}

app = FastAPI(title="Rock Climb Beta")


@app.middleware("http")
async def _no_stale_page(request, call_next):
    """Make the browser re-check the page and its JS/CSS, so edits show up on a normal reload."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _limit(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def _decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not read that image.")
    return _limit(img)


def _example_path(rel: str) -> Path:
    p = (EXAMPLES_DIR / rel).resolve()
    if EXAMPLES_DIR.resolve() not in p.parents or not p.is_file():
        raise HTTPException(404, f"No example image {rel!r}")
    return p


@lru_cache(maxsize=64)
def _example_image(rel: str) -> np.ndarray:
    return _limit(cv2.imread(str(_example_path(rel))))


_cache: dict[tuple, dict] = {}
_cache_lock = threading.Lock()


def _cached(key: tuple, fn):
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    val = fn()
    with _cache_lock:
        _cache[key] = val
    return val


async def _load_image(file: UploadFile | None, example: str | None) -> tuple[np.ndarray, str | None]:
    if file is not None and file.filename:
        return _decode(await file.read()), None
    if example:
        return _example_image(example), example
    raise HTTPException(400, "Send an image file or an example path.")


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _file_tag(path: str, size: int, mtime: float) -> str:
    """Short content hash, so a changed example photo gets a new URL and browsers don't show a stale copy."""
    import hashlib
    return hashlib.md5(Path(path).read_bytes()).hexdigest()[:8]


def _tag(p: Path) -> str:
    st = p.stat()
    return _file_tag(str(p), st.st_size, st.st_mtime)


@app.get("/api/examples")
def list_examples():
    sets = []
    for d in sorted(p for p in EXAMPLES_DIR.iterdir() if p.is_dir()):
        wall = d / "wall.jpg"
        climbers = sorted(d.glob("climber-*.jpg"))
        if not wall.exists() or not climbers:
            continue
        name, blurb = EXAMPLE_INFO.get(d.name, (d.name.replace("-", " ").title(), ""))
        sets.append({
            "id": d.name,
            "name": name,
            "blurb": blurb,
            "wall": f"{d.name}/wall.jpg",
            "climbers": [f"{d.name}/{c.name}" for c in climbers],
            "tags": {f"{d.name}/{p.name}": _tag(p) for p in [wall, *climbers]},
        })
    order = list(EXAMPLE_INFO)
    sets.sort(key=lambda s: order.index(s["id"]) if s["id"] in order else 99)
    return sets


@app.post("/api/holds")
async def api_holds(file: UploadFile | None = File(None), example: str | None = Form(None),
                    conf: float | None = Form(None),
                    outlines: bool = Form(False)):
    img, ex = await _load_image(file, example)
    conf = None if conf is None else float(np.clip(conf, 0.05, 0.9))
    t = time.perf_counter()
    run = lambda: detect_holds(img, conf=conf, outlines=outlines)
    res = await run_in_threadpool(_cached, ("holds", ex, conf, outlines), run) if ex \
        else await run_in_threadpool(run)
    return {**res, "ms": round((time.perf_counter() - t) * 1000)}


@app.post("/api/pose")
async def api_pose(file: UploadFile | None = File(None), example: str | None = Form(None),
                   model: str = Form("w48")):
    if model not in ("w48", "w32"):
        raise HTTPException(400, "model must be w48 or w32")
    img, ex = await _load_image(file, example)
    t = time.perf_counter()
    run = lambda: estimate_pose(img, model=model, max_people=3)  # the climber is picked against the holds
    res = await run_in_threadpool(_cached, ("pose", ex, model), run) if ex else await run_in_threadpool(run)
    return {**res, "ms": round((time.perf_counter() - t) * 1000)}


@app.post("/api/next-move")
async def api_next_move(payload: dict):
    try:
        holds = payload["holds"]
        people = payload.get("people")
        poses = payload["poses"] if not people else people[0]
    except KeyError as e:
        raise HTTPException(400, f"missing {e}")
    track = payload.get("track")
    size = payload.get("pose_size")
    t = time.perf_counter()
    res = await run_in_threadpool(recommend, poses, holds, track, int(payload.get("top_k", 6)),
                                  tuple(size) if size else None, people)
    return {**res, "ms": round((time.perf_counter() - t) * 1000)}


# --------------------------------------------------------------------------
# Static files + warm-up
# --------------------------------------------------------------------------

app.mount("/examples", StaticFiles(directory=EXAMPLES_DIR), name="examples")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health():
    return JSONResponse({"ok": True})


@app.post("/events")
def scheduled_ping():
    """Non-HTTP Lambda events (the every-5-minutes keep-warm schedule) arrive here via the
    Lambda Web Adapter: keep this container's models loaded."""
    return warm()


@app.get("/api/warm")
def warm():
    """Load every model now (the page calls this when someone opens "Your photos").

    On a serverless cold start this takes several seconds; doing it while they pick
    photos keeps their first upload fast.
    """
    from climbbeta import move_model

    global _warmed
    t = time.perf_counter()
    if not _warmed:
        # Run one real photo through each model: on Lambda the image's code is fetched lazily,
        # so the first inference (not just loading the weights) is the slow part.
        s = list_examples()[0]
        detect_holds(_example_image(s["wall"]))
        estimate_pose(_example_image(s["climbers"][0]), model="w48")
        move_model.get_bundle()
        _warmed = True
    return {"ok": True, "ms": round((time.perf_counter() - t) * 1000)}


_warmed = False


def _warm_up():
    """Load every model and pre-compute the example results so the page is snappy."""
    t = time.perf_counter()
    try:
        for s in list_examples():
            img = _example_image(s["wall"])
            _cached(("holds", s["wall"], None, False), lambda: detect_holds(img))
            for c in s["climbers"]:
                cimg = _example_image(c)
                _cached(("pose", c, "w48"), lambda: estimate_pose(cimg, model="w48"))
        log.info("warm-up done in %.1fs", time.perf_counter() - t)
    except Exception:
        log.exception("warm-up failed")


def _load_precomputed() -> int:
    """Seed the cache from examples/results.json (scripts/precompute_examples.py) if it's current."""
    path = EXAMPLES_DIR / "results.json"
    if not path.exists():
        return 0
    try:
        sys.path.insert(0, str(Path(__file__).parent / "scripts"))
        from precompute_examples import fingerprint
        data = json.loads(path.read_text())
        if data.get("fingerprint") != fingerprint():
            log.warning("examples/results.json is out of date; run scripts/precompute_examples.py")
            return 0
    except Exception:
        log.exception("couldn't read examples/results.json")
        return 0
    with _cache_lock:
        for wall, res in data["holds"].items():
            _cache[("holds", wall, None, False)] = res
        for climber, res in data["pose"].items():
            _cache[("pose", climber, "w48")] = res
    return len(data["holds"]) + len(data["pose"])


@app.on_event("startup")
async def _startup():
    n = _load_precomputed()
    log.info("loaded %d precomputed example results", n)
    # On AWS Lambda the CPU is frozen between requests, so a background warm-up would only
    # slow cold starts down; locally it pre-loads the models for snappy uploads.
    if not os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        threading.Thread(target=_warm_up, daemon=True).start()


if __name__ == "__main__":
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    print(f"\n  Rock Climb Beta -> http://localhost:{a.port}\n")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
