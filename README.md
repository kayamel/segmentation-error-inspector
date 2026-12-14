# segmentation-error-inspector

[TÃ¼rkÃ§e DokÃ¼mantasyon](README.tr.md)

A single mean Dice or IoU score does not tell you where a segmentation model fails. A model that misses every small lesion, one that draws object boundaries too wide, and one that hallucinates blobs on empty background can all end up with the same number. This is a common situation with medical and satellite imagery, where objects are small and the background is large.

This tool compares a binary prediction mask against a ground-truth mask. It splits every pixel into TP, FP, FN and TN regions, computes Dice, IoU, Precision and Recall, assigns one of five diagnosis labels that names the dominant error type, and renders a color-coded error overlay so you can see where the errors are.

It depends only on the standard library, `numpy` and `Pillow`.

![Segmentation Error Scenarios](docs/error_scenarios.png)

## Error Diagnosis Categories

Let `gt_area = TP + FN` and `pred_area = TP + FP`. Rules are checked in this order:

| Label | Triggered when |
| --- | --- |
| `missed_foreground` | Ground truth has positive pixels and the prediction is completely empty, or Recall is below 0.5. |
| `spurious_prediction` | Ground truth is completely empty and the prediction has positive pixels, or Precision is below 0.5. |
| `boundary_overreach` | Recall and Precision are both acceptable, `max(FP, FN) / gt_area >= 0.1`, and `FP > FN`. The model draws the object larger than it is. |
| `boundary_underreach` | Same as above, but `FN >= FP`. The model draws the object smaller than it is. |
| `balanced` | Both masks are empty, or `max(FP, FN) / gt_area < 0.1`. |

If Recall and Precision are both below 0.5, the lower of the two decides between `missed_foreground` and `spurious_prediction`.

The thresholds (0.5, 0.5, 0.1) are constants at the top of `src/analysis.py` and are starting points, not calibrated values. Adjust them for your data.

Edge cases: when both masks are empty, Dice, IoU, Precision and Recall are all 1.0. When only the prediction is empty, Precision is 1.0 (nothing wrong was predicted); when only the ground truth is empty, Recall is 1.0 (nothing was there to miss).

## Visual Error Overlay

`render_error_overlay(ground_truth, prediction, background=None)` returns an RGB `PIL.Image`:

| Color | Meaning |
| --- | --- |
| Green | TP: predicted and in ground truth |
| Red | FP: predicted but not in ground truth |
| Blue | FN: in ground truth but not predicted |
| Black | Background (TN). If a `background` array is passed, it shows through instead. |

## Project Structure

```
.
â”œâ”€â”€ cli.py              command line entry point (file mode and demo mode)
â”œâ”€â”€ requirements.txt    numpy, Pillow
â”œâ”€â”€ pytest.ini          pytest configuration (adds the project root to the import path)
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ analysis.py     validation, confusion counts, metrics, diagnosis
â”‚   â””â”€â”€ overlay.py      error overlay rendering
â””â”€â”€ tests/
    â”œâ”€â”€ test_analysis.py
    â””â”€â”€ test_overlay.py overlay and CLI file-mode tests
```

## Getting Started

```
pip install -r requirements.txt
pytest
```

Compare two mask images on disk and write the overlay:

```
python cli.py --gt ground_truth.png --pred prediction.png --out overlay.png
```

Run the built-in demo, which generates four synthetic error scenarios and saves masks and overlays into the given directory:

```
python cli.py --demo --out-dir output
```

Run the commands from the project root so that `src` can be imported.

## Example Demo Output

Output of `python cli.py --demo --out-dir output`:

```
1_missed_lesion        dice=0.000 iou=0.000 precision=1.000 recall=0.000 tp=0 fp=0 fn=49 tn=16335 diagnosis=missed_foreground
2_spurious_blob        dice=0.000 iou=0.000 precision=0.000 recall=1.000 tp=0 fp=253 fn=0 tn=16131 diagnosis=spurious_prediction
3_boundary_overreach   dice=0.821 iou=0.696 precision=0.696 recall=1.000 tp=2821 fp=1232 fn=0 tn=12331 diagnosis=boundary_overreach
4_balanced             dice=0.978 iou=0.958 precision=0.978 recall=0.978 tp=2760 fp=61 fn=61 tn=13502 diagnosis=balanced
```

For each scenario the demo writes `<name>_gt.png`, `<name>_pred.png` and `<name>_overlay.png`.

## Current Limitations

- Only binary 2D masks are accepted, with values `0/1` or `0/255`. Anything else (intermediate gray values, 3-channel arrays, different shapes) raises `ValueError`.
- Multi-class masks and probability maps are not thresholded for you. Convert them to a binary mask first.
- There is no connected-component analysis. The tool does not count lesions or report how many separate objects were missed; a prediction that finds one of ten lesions is judged only by pixel totals.
- The diagnosis returns a single label per image, based on global pixel counts. An image with both a missed lesion and a spurious blob gets whichever rule fires first.

Licensed under the [MIT License](LICENSE).
