"""Turn media files into model-ready parts: downscaled images, and timestamped frames from videos (via ffmpeg)."""
from __future__ import annotations

import io
import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

MAX_FRAMES = 16
FRAME_HEIGHT = 512
MAX_IMAGE_SIDE = 1024


@dataclass(frozen=True)
class Frame:
    t: float  # seconds from the start of the ORIGINAL video
    jpeg: bytes


def find_ffmpeg() -> str | None:
    """System ffmpeg if present, else the binary bundled with imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def video_duration(path: Path, ffmpeg: str) -> float:
    """Read 'Duration: HH:MM:SS.xx' from ffmpeg's banner, so we do not depend on ffprobe."""
    out = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True, errors="replace").stderr
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", out)
    if not m:
        raise RuntimeError(f"cannot read duration of {path.name}")
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def extract_frames(path: Path, max_frames: int = MAX_FRAMES) -> list[Frame]:
    """About one frame per second, at most max_frames, each stamped with its time in the original video."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found (install it or `pip install imageio-ffmpeg`)")
    duration = video_duration(path, ffmpeg)
    n = max(1, min(max_frames, math.ceil(duration)))
    step = duration / n
    frames = []
    for i in range(n):
        t = round(i * step, 2)
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1",
             "-vf", f"scale=-2:{FRAME_HEIGHT}", "-f", "image2pipe", "-c:v", "mjpeg", "-"],
            capture_output=True)
        if proc.returncode == 0 and proc.stdout[:2] == b"\xff\xd8":
            frames.append(Frame(t, proc.stdout))
    return frames


def image_part(path: Path, max_side: int = MAX_IMAGE_SIDE) -> tuple[str, bytes]:
    """Return ('image/jpeg', bytes) with the longest side at most max_side."""
    from PIL import Image

    with Image.open(path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=85)
    return "image/jpeg", buf.getvalue()
