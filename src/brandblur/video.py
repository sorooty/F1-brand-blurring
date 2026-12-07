"""Video IO with PyAV. Frames are streamed, never a whole video in memory."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from brandblur.geometry import Image


@dataclass(frozen=True, slots=True)
class Frame:
    index: int
    """Decode order index, 0-based, counted over every frame even when sampling."""
    time_s: float
    image: Image
    """BGR, uint8."""


def iter_frames(path: Path, every: int = 1) -> Iterator[Frame]:
    """Yield one frame out of `every`. Decodes all frames so indices stay exact."""
    if every < 1:
        msg = f"every must be >= 1, got {every}"
        raise ValueError(msg)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for i, frame in enumerate(container.decode(stream)):
            if i % every == 0:
                image = np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8)
                yield Frame(i, float(frame.time or 0.0), image)


def write_video(path: Path, frames: Iterable[Image], fps: int, codec: str = "mpeg4") -> int:
    """Encode BGR frames to a video file, return the frame count.

    Default codec is FFmpeg's native MPEG-4: no GPL encoder involved (see ADR 0002).
    """
    count = 0
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=Fraction(fps))
        if not isinstance(stream, av.VideoStream):
            msg = f"{codec} is not a video codec"
            raise ValueError(msg)
        stream.pix_fmt = "yuv420p"
        for image in frames:
            if count == 0:
                stream.height, stream.width = image.shape[:2]
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
            count += 1
        container.mux(stream.encode(None))
    return count
