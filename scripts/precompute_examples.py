"""Pre-compute hold and pose results for every example photo -> examples/results.json.

The server loads this at startup, so the examples show instantly even on a cold
serverless start. Re-run after changing a model or adding an example:

    python scripts/precompute_examples.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402  (same image loading + resizing the API uses)
from climbbeta.holds import detect_holds  # noqa: E402
from climbbeta.pose import estimate_pose  # noqa: E402


def fingerprint() -> str:
    """Changes whenever a model or an example photo changes."""
    h = hashlib.sha256()
    for p in sorted((ROOT / "models").glob("*.pt")) + sorted((ROOT / "models").glob("*.onnx")) + \
            sorted(server.EXAMPLES_DIR.glob("*/*.jpg")):
        if "w32" in p.name:
            continue
        h.update(p.name.encode()); h.update(str(p.stat().st_size).encode())
    return h.hexdigest()[:16]


def main():
    out = {"fingerprint": fingerprint(), "holds": {}, "pose": {}}
    for s in server.list_examples():
        out["holds"][s["wall"]] = detect_holds(server._example_image(s["wall"]))
        for c in s["climbers"]:
            out["pose"][c] = estimate_pose(server._example_image(c), model="w48", max_people=3)
        print("done", s["id"], flush=True)
    path = server.EXAMPLES_DIR / "results.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
