import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.overlay import render_error_overlay

ROOT = Path(__file__).resolve().parent.parent


def masks():
    gt = np.zeros((4, 4), np.uint8)
    pred = np.zeros((4, 4), np.uint8)
    gt[0, 0] = gt[0, 1] = 1
    pred[0, 1] = pred[1, 1] = 1
    return gt, pred


def test_overlay_pixel_colors():
    gt, pred = masks()
    img = render_error_overlay(gt, pred)
    assert img.mode == "RGB" and img.size == (4, 4)
    assert img.getpixel((1, 0)) == (0, 255, 0)
    assert img.getpixel((1, 1)) == (255, 0, 0)
    assert img.getpixel((0, 0)) == (0, 0, 255)
    assert img.getpixel((3, 3)) == (0, 0, 0)


def test_overlay_keeps_background_where_correct_negative():
    gt, pred = masks()
    bg = np.full((4, 4), 77, np.uint8)
    img = render_error_overlay(gt, pred, background=bg)
    assert img.getpixel((3, 3)) == (77, 77, 77)
    assert img.getpixel((1, 0)) == (0, 255, 0)


def test_overlay_background_shape_mismatch_raises():
    gt, pred = masks()
    with pytest.raises(ValueError, match="background"):
        render_error_overlay(gt, pred, background=np.zeros((2, 2), np.uint8))


def test_overlay_accepts_0_255_masks():
    gt, pred = masks()
    assert render_error_overlay(gt * 255, pred * 255).tobytes() == render_error_overlay(gt, pred).tobytes()


def test_cli_file_mode_writes_overlay(tmp_path):
    gt, pred = masks()
    Image.fromarray(gt * 255).save(tmp_path / "gt.png")
    Image.fromarray(pred * 255).save(tmp_path / "pred.png")
    out = tmp_path / "overlay.png"
    r = subprocess.run(
        [sys.executable, "cli.py", "--gt", str(tmp_path / "gt.png"),
         "--pred", str(tmp_path / "pred.png"), "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    assert "tp=1 fp=1 fn=1 tn=13" in r.stdout
    img = Image.open(out)
    assert img.getpixel((1, 0)) == (0, 255, 0)
    assert img.getpixel((1, 1)) == (255, 0, 0)
    assert img.getpixel((0, 0)) == (0, 0, 255)
