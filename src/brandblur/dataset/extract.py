"""Sample frames from a local video into data/frames/<race>/.

Usage: python -m brandblur.dataset.extract VIDEO --race 2026-monaco --every 25
"""

import argparse
import logging
from pathlib import Path

import cv2

from brandblur.dataset.naming import check_race, frame_name
from brandblur.video import iter_frames

log = logging.getLogger(__name__)


def extract(video: Path, race: str, every: int, out_dir: Path, jpeg_quality: int = 95) -> int:
    """Write one frame out of `every` as JPEG, return the number written."""
    target = out_dir / check_race(race)
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    for frame in iter_frames(video, every):
        path = target / frame_name(race, frame.index)
        if not cv2.imwrite(str(path), frame.image, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
            msg = f"cannot write {path}"
            raise OSError(msg)
        count += 1
    return count


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--race", required=True)
    p.add_argument("--every", type=int, default=25, help="keep 1 frame out of N")
    p.add_argument("--out", type=Path, default=Path("data/frames"))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    n = extract(args.video, args.race, args.every, args.out)
    log.info("wrote %d frames for race %s", n, args.race)


if __name__ == "__main__":
    main()
