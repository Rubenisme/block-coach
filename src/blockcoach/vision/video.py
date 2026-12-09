"""Decode recordings with PyAV and turn them into timestamped observations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import av
import cv2
import numpy as np

from .cells import Observation, recognize
from .grid import Geometry, detect_geometry, detect_geometry_robust

WORK_WIDTH = 420  # frames are downscaled to about this width before recognition


@dataclass
class FrameObs:
    t: float
    index: int
    obs: Observation


def _rotate(img: np.ndarray, rotation: int) -> np.ndarray:
    rot = int(rotation or 0) % 360
    if rot == 90:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if rot == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def _scale(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= WORK_WIDTH * 1.15:
        return img
    f = WORK_WIDTH / w
    return cv2.resize(img, (WORK_WIDTH, int(round(h * f))), interpolation=cv2.INTER_AREA)


def iter_frames(path: str, every: int = 1) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (index, pts seconds, BGR frame) honouring rotation metadata."""
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for i, f in enumerate(c.decode(s)):
            if i % every:
                continue
            t = float(f.pts * s.time_base) if f.pts is not None else i / float(s.average_rate or 30)
            img = f.to_ndarray(format="bgr24")
            img = _rotate(img, getattr(f, "rotation", 0))
            yield i, t, _scale(img)


def video_info(path: str) -> dict:
    with av.open(path) as c:
        s = c.streams.video[0]
        dur = float(c.duration / av.time_base) if c.duration else None
        return {
            "duration": dur,
            "width": s.codec_context.width,
            "height": s.codec_context.height,
            "codec": s.codec_context.name,
            "fps": float(s.average_rate) if s.average_rate else None,
            "frames": s.frames,
        }


def frame_at(path: str, t: float) -> np.ndarray | None:
    """Return the first frame with pts >= t."""
    with av.open(path) as c:
        s = c.streams.video[0]
        c.seek(int(max(0.0, t - 1.0) / s.time_base), stream=s, backward=True)
        for f in c.decode(s):
            ft = float(f.pts * s.time_base)
            if ft >= t - 1e-3:
                return _scale(_rotate(f.to_ndarray(format="bgr24"), getattr(f, "rotation", 0)))
    return None


def observe_video(path: str, every: int = 2,
                  progress: Callable[[float], None] | None = None) -> tuple[Geometry, list[FrameObs]]:
    """Recognise every ``every``-th frame. Geometry is fixed per video."""
    info = video_info(path)
    total = info["frames"] or 1
    # geometry from frames spread over the video
    samples = []
    step = max(1, total // 24)
    for i, _, img in iter_frames(path, every=step):
        samples.append(img)
    g = detect_geometry_robust(samples)
    if g is None:
        raise ValueError("could not find the 8x8 board in this video")
    out: list[FrameObs] = []
    for i, t, img in iter_frames(path, every=every):
        out.append(FrameObs(t, i, recognize(img, g)))
        if progress and i % 60 == 0:
            progress(min(1.0, i / total))
    return g, out


def observe_image(img: np.ndarray) -> Observation:
    g = detect_geometry(img)
    if g is None:
        raise ValueError("could not find the 8x8 board in this image")
    return recognize(img, g)
