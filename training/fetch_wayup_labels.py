"""Download only the annotation files from The Way Up dataset, without the 20.9 GB of video.

The Way Up: A Dataset for Hold Usage Detection in Sport Climbing (Maschek & Schedl, CVsports @ CVPR 2025)
https://zenodo.org/records/15196867  -  CC BY 4.0

A zip keeps its table of contents at the end, so we read that with HTTP range
requests, then fetch just the bytes of the small (non-video) members.

    python training/fetch_wayup_labels.py --list            # show what's inside
    python training/fetch_wayup_labels.py --out data/the-way-up
"""
from __future__ import annotations

import argparse
import http.client
import io
import time
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/records/15196867/files/dataset.zip?download=1"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
UA = {"User-Agent": "rock-climb-beta-dataset-fetch/1.0"}


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file, fetched in cached blocks via HTTP Range."""

    BLOCK = 1 << 20  # 1 MiB
    MAX_CACHED = 64  # blocks kept in memory (videos stream through, so keep the cache small)

    def __init__(self, url: str):
        self.url, self.pos, self.cache, self.fetched = url, 0, {}, 0
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req) as r:
            if r.status != 206:
                raise RuntimeError("server does not support range requests")
            self.size = int(r.headers["Content-Range"].split("/")[-1])
            self.url = r.url  # follow redirects once

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _block(self, i: int) -> bytes:
        if i not in self.cache:
            start, end = i * self.BLOCK, min((i + 1) * self.BLOCK, self.size) - 1
            req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={start}-{end}"})
            for attempt in range(5):  # Zenodo occasionally drops a connection mid-block
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        self.cache[i] = r.read()
                    while len(self.cache) > self.MAX_CACHED:
                        self.cache.pop(next(iter(self.cache)))  # oldest first
                    break
                except (OSError, http.client.HTTPException):
                    if attempt == 4:
                        raise
                    time.sleep(2 * (attempt + 1))
            self.fetched += len(self.cache[i])
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            i, off = divmod(self.pos, self.BLOCK)
            chunk = self._block(i)[off: off + n - len(out)]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="only list the zip's contents")
    ap.add_argument("--out", type=Path, default=Path("data/the-way-up"))
    ap.add_argument("--max-mb", type=float, default=100, help="skip any single non-video file bigger than this")
    ap.add_argument("--videos-720p", action="store_true",
                    help="also fetch the 720p videos (~0.5 GB, the ones the labels refer to); never the 4K copies")
    a = ap.parse_args()

    f = HTTPRangeFile(URL)
    z = zipfile.ZipFile(f)
    infos = [i for i in z.infolist() if not i.is_dir()]
    videos = [i for i in infos if Path(i.filename).suffix.lower() in VIDEO_EXTS]
    others = [i for i in infos if i not in videos]
    print(f"zip: {f.size / 1e9:.1f} GB, {len(infos)} files "
          f"({len(videos)} videos, {sum(i.file_size for i in videos) / 1e9:.1f} GB)")
    for i in others:
        print(f"  {i.file_size / 1e6:9.2f} MB  {i.filename}")
    if a.list:
        print(f"read {f.fetched / 1e6:.1f} MB to list the contents")
        return

    a.out.mkdir(parents=True, exist_ok=True)
    for i in others:
        if i.file_size > a.max_mb * 1e6:
            print(f"  skipped (>{a.max_mb:g} MB): {i.filename}")
            continue
        dest = (a.out / i.filename).resolve()
        if a.out.resolve() not in dest.parents:  # never write outside --out
            print(f"  skipped (unsafe path): {i.filename}")
            continue
        if dest.exists() and dest.stat().st_size == i.file_size:
            continue  # already downloaded
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(z.read(i))
    if a.videos_720p:
        import shutil
        small = [i for i in videos if "_large" not in i.filename]
        for n, i in enumerate(small, 1):
            dest = (a.out / i.filename).resolve()
            if a.out.resolve() not in dest.parents:
                print(f"  skipped (unsafe path): {i.filename}")
                continue
            if dest.exists() and dest.stat().st_size == i.file_size:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_suffix(".part")
            with z.open(i) as src, open(part, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            part.rename(dest)
            print(f"  video {n}/{len(small)}: {i.filename} ({i.file_size / 1e6:.0f} MB)", flush=True)
    print(f"downloaded {f.fetched / 1e6:.1f} MB in total into {a.out}")


if __name__ == "__main__":
    main()
