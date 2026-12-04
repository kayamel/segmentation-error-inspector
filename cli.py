import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from src.analysis import analyze
from src.overlay import render_error_overlay

SIZE = 128


def disc(cx, cy, r):
    yy, xx = np.mgrid[:SIZE, :SIZE]
    return ((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r).astype(np.uint8)


def demo_cases():
    empty = np.zeros((SIZE, SIZE), np.uint8)
    organ = disc(64, 64, 30)
    return {
        "1_missed_lesion": (disc(90, 40, 4), empty),
        "2_spurious_blob": (empty, disc(30, 95, 9)),
        "3_boundary_overreach": (organ, disc(64, 64, 36)),
        "4_balanced": (organ, disc(65, 64, 30)),
    }


def load_mask(path):
    return np.array(Image.open(path).convert("L"))


def print_result(name, r):
    print(
        f"{name:<22} dice={r['dice']:.3f} iou={r['iou']:.3f} "
        f"precision={r['precision']:.3f} recall={r['recall']:.3f} "
        f"tp={r['tp']} fp={r['fp']} fn={r['fn']} tn={r['tn']} "
        f"diagnosis={r['diagnosis']}"
    )


def run_demo(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (gt, pred) in demo_cases().items():
        Image.fromarray(gt * 255).save(out_dir / f"{name}_gt.png")
        Image.fromarray(pred * 255).save(out_dir / f"{name}_pred.png")
        render_error_overlay(gt, pred).save(out_dir / f"{name}_overlay.png")
        print_result(name, analyze(gt, pred))


def run_files(gt_path, pred_path, out_path):
    gt, pred = load_mask(gt_path), load_mask(pred_path)
    print_result(Path(pred_path).name, analyze(gt, pred))
    render_error_overlay(gt, pred).save(out_path)


def main():
    p = argparse.ArgumentParser(description="Binary segmentation error inspector")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--gt", type=Path)
    p.add_argument("--pred", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    if a.demo:
        if not a.out_dir:
            p.error("--demo requires --out-dir")
        run_demo(a.out_dir)
    else:
        if not (a.gt and a.pred and a.out):
            p.error("provide --demo --out-dir, or --gt --pred --out")
        run_files(a.gt, a.pred, a.out)


if __name__ == "__main__":
    main()
