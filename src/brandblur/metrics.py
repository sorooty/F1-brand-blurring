"""Detection metrics per frame and over a run. Recall first, then precision."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from brandblur.geometry import Detection, Mask, iou, quad_mask, quad_to_box


@dataclass(frozen=True, slots=True)
class FrameStats:
    tp: int
    fp: int
    fn: int
    iou_sum: float
    """Sum of IoU over true positives."""
    covered_px: int
    """Ground-truth pixels inside at least one predicted quad."""
    gt_px: int


@dataclass(frozen=True, slots=True)
class Report:
    recall: float
    precision: float
    mean_iou: float
    coverage: float
    """Masked-pixel coverage: covered_px / gt_px over the run."""
    ms_per_frame: float


def match(
    preds: Sequence[Detection], truths: Sequence[Detection], iou_thr: float = 0.5
) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching by descending box IoU, same brand only.

    Returns (pred_index, truth_index, iou) for pairs with iou >= iou_thr.
    """
    truth_boxes = [quad_to_box(t.quad) for t in truths]
    pairs = [
        (score, i, j)
        for i, p in enumerate(preds)
        for j, t in enumerate(truths)
        if p.brand == t.brand and (score := iou(quad_to_box(p.quad), truth_boxes[j])) >= iou_thr
    ]
    pairs.sort(reverse=True)
    used_p: set[int] = set()
    used_t: set[int] = set()
    out: list[tuple[int, int, float]] = []
    for score, i, j in pairs:
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            out.append((i, j, score))
    return out


def _union_mask(dets: Sequence[Detection], shape: tuple[int, int]) -> Mask:
    mask = np.zeros(shape, dtype=np.bool_)
    for d in dets:
        mask |= quad_mask(d.quad, shape)
    return mask


def frame_stats(
    preds: Sequence[Detection], truths: Sequence[Detection], shape: tuple[int, int]
) -> FrameStats:
    """Counts for one frame. Coverage uses the union of masks, brand-agnostic."""
    matched = match(preds, truths)
    gt = _union_mask(truths, shape)
    covered = gt & _union_mask(preds, shape)
    tp = len(matched)
    return FrameStats(
        tp=tp,
        fp=len(preds) - tp,
        fn=len(truths) - tp,
        iou_sum=sum(m[2] for m in matched),
        covered_px=int(covered.sum()),
        gt_px=int(gt.sum()),
    )


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def summarize(stats: Iterable[FrameStats], elapsed_s: float, n_frames: int) -> Report:
    """Aggregate over frames (micro average). Empty denominators give 0.0."""
    tp = fp = fn = covered = gt = 0
    iou_sum = 0.0
    for s in stats:
        tp += s.tp
        fp += s.fp
        fn += s.fn
        iou_sum += s.iou_sum
        covered += s.covered_px
        gt += s.gt_px
    return Report(
        recall=_ratio(tp, tp + fn),
        precision=_ratio(tp, tp + fp),
        mean_iou=_ratio(iou_sum, tp),
        coverage=_ratio(covered, gt),
        ms_per_frame=_ratio(elapsed_s * 1000, n_frames),
    )
