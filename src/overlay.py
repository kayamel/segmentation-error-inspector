import numpy as np
from PIL import Image

from src.analysis import to_bool_masks

TP_COLOR = (0, 255, 0)
FP_COLOR = (255, 0, 0)
FN_COLOR = (0, 0, 255)


def render_error_overlay(ground_truth, prediction, background=None):
    gt, pred = to_bool_masks(ground_truth, prediction)
    if background is None:
        canvas = np.zeros((*gt.shape, 3), dtype=np.uint8)
    else:
        canvas = np.array(Image.fromarray(np.asarray(background)).convert("RGB"))
        if canvas.shape[:2] != gt.shape:
            raise ValueError(f"background shape {canvas.shape[:2]} does not match masks {gt.shape}")
    canvas[gt & pred] = TP_COLOR
    canvas[~gt & pred] = FP_COLOR
    canvas[gt & ~pred] = FN_COLOR
    return Image.fromarray(canvas, "RGB")
