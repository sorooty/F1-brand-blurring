from pathlib import Path

import numpy as np
import pytest

from brandblur.video import iter_frames, write_video


def clip(tmp_path: Path, n: int = 10) -> Path:
    path = tmp_path / "clip.mp4"
    frames = (np.full((64, 96, 3), i * 20, dtype=np.uint8) for i in range(n))
    assert write_video(path, frames, fps=25) == n
    return path


def test_iter_frames_samples_with_exact_indices(tmp_path: Path) -> None:
    frames = list(iter_frames(clip(tmp_path), every=3))
    assert [f.index for f in frames] == [0, 3, 6, 9]
    assert frames[1].time_s == pytest.approx(3 / 25)
    assert frames[0].image.shape == (64, 96, 3)


def test_iter_frames_rejects_bad_step(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="every"):
        next(iter_frames(clip(tmp_path), every=0))
