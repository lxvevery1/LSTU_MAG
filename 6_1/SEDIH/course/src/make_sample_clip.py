"""Демонстрационный клип: сборка источника из кадров CMU и пост-рендер.

По умолчанию берёт первые 40 уникальных кадров клипа ``Berry_roof_story``
из набора Voxel51/hand-keypoints (720x576, 10 fps), склеивает их в
``results/renders/sample_clip_source.mp4`` и запускает ``infer_video.py``
с позой на каждом кадре и без EMA-сглаживания.

Запуск:
    python src/make_sample_clip.py
    python src/make_sample_clip.py --clip Berry_sermon_story --frames 30
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import cv2

from common import RAW, RESULTS

RENDERS = RESULTS / "renders"


def unique_frames(clip: str, limit: int) -> list[tuple[int, Path]]:
    """Первые `limit` уникальных кадров клипа (по номеру кадра)."""
    data = RAW / "hf" / "data"
    pattern = re.compile(r"_(\d+)_l\.jpg$")
    frames: dict[int, Path] = {}
    for path in sorted(data.glob(f"{clip}*_l.jpg")):
        m = pattern.search(path.name)
        if m:
            frames.setdefault(int(m.group(1)), path)
    if not frames:
        raise SystemExit(f"не найдены кадры клипа {clip!r} в {data}")
    return sorted(frames.items())[:limit]


def build_source(clip: str, limit: int, path: Path) -> list[tuple[int, Path]]:
    frames = unique_frames(clip, limit)
    first = cv2.imread(str(frames[0][1]))
    if first is None:
        raise SystemExit(f"не читается {frames[0][1]}")
    h, w = first.shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    if not writer.isOpened():
        raise SystemExit(f"не открылся VideoWriter: {path}")
    for _, src in frames:
        img = cv2.imread(str(src))
        if img is None or img.shape[:2] != (h, w):
            raise SystemExit(f"проблема с кадром {src}")
        writer.write(img)
    writer.release()
    print(f"источник: {path} ({len(frames)} кадров, {w}x{h}, 10 fps)")
    return frames


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", default="Berry_roof_story")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--out", type=Path, default=RENDERS / "sample_clip.mp4")
    args = ap.parse_args()

    RENDERS.mkdir(parents=True, exist_ok=True)
    source = RENDERS / "sample_clip_source.mp4"
    dump = RENDERS / "sample_clip.jsonl"
    build_source(args.clip, args.frames, source)

    cmd = [
        sys.executable, str(Path(__file__).with_name("infer_video.py")),
        str(source),
        "--pose-every", "1",
        "--smooth", "0",
        "-o", str(args.out),
        "--dump", str(dump),
    ]
    print("рендер:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
