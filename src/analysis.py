import numpy as np

RECALL_CRITICAL = 0.5
PRECISION_LOW = 0.5
BOUNDARY_TOLERANCE = 0.1


def to_bool_masks(ground_truth, prediction):
    gt = np.asarray(ground_truth)
    pred = np.asarray(prediction)
    if gt.ndim != 2 or pred.ndim != 2:
        raise ValueError(f"masks must be 2D, got {gt.ndim}D and {pred.ndim}D")
    if gt.shape != pred.shape:
        raise ValueError(f"shape mismatch: {gt.shape} vs {pred.shape}")
    for name, m in (("ground_truth", gt), ("prediction", pred)):
        if not np.isin(m, (0, 1, 255)).all():
            raise ValueError(f"{name} must contain only 0/1 or 0/255 values")
    return gt > 0, pred > 0


def confusion(ground_truth, prediction):
    gt, pred = to_bool_masks(ground_truth, prediction)
    return {
        "tp": int(np.sum(gt & pred)),
        "fp": int(np.sum(~gt & pred)),
        "fn": int(np.sum(gt & ~pred)),
        "tn": int(np.sum(~gt & ~pred)),
    }


def compute_metrics(ground_truth, prediction):
    c = confusion(ground_truth, prediction)
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    union = tp + fp + fn
    # both masks empty counts as a perfect match; empty side counts as nothing wrong
    return {
        "dice": 1.0 if union == 0 else 2 * tp / (2 * tp + fp + fn),
        "iou": 1.0 if union == 0 else tp / union,
        "precision": 1.0 if tp + fp == 0 else tp / (tp + fp),
        "recall": 1.0 if tp + fn == 0 else tp / (tp + fn),
    }


def diagnose(ground_truth, prediction):
    c = confusion(ground_truth, prediction)
    m = compute_metrics(ground_truth, prediction)
    gt_area = c["tp"] + c["fn"]
    pred_area = c["tp"] + c["fp"]

    if gt_area == 0:
        return "balanced" if pred_area == 0 else "spurious_prediction"
    if pred_area == 0:
        return "missed_foreground"

    missed = m["recall"] < RECALL_CRITICAL
    spurious = m["precision"] < PRECISION_LOW
    if missed and spurious:
        return "missed_foreground" if m["recall"] <= m["precision"] else "spurious_prediction"
    if missed:
        return "missed_foreground"
    if spurious:
        return "spurious_prediction"

    if max(c["fp"], c["fn"]) / gt_area < BOUNDARY_TOLERANCE:
        return "balanced"
    return "boundary_overreach" if c["fp"] > c["fn"] else "boundary_underreach"


def analyze(ground_truth, prediction):
    return {
        **compute_metrics(ground_truth, prediction),
        **confusion(ground_truth, prediction),
        "diagnosis": diagnose(ground_truth, prediction),
    }
