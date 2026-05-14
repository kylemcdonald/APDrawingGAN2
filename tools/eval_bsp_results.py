from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def mean_distance_to_mask(source: np.ndarray, target: np.ndarray) -> float:
    if not source.any():
        return float("inf")
    if not target.any():
        return float(source.shape[0] + source.shape[1])
    distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 3)
    return float(distance[source].mean())


def evaluate_pair(fake: np.ndarray, target: np.ndarray, dark_threshold: float, line_weight: float) -> dict[str, float]:
    abs_error = np.abs(fake - target)
    target_lines = target < dark_threshold
    fake_lines = fake < dark_threshold
    weights = 1.0 + target_lines.astype(np.float32) * line_weight

    overlap = np.logical_and(fake_lines, target_lines).sum()
    precision = float(overlap / max(1, fake_lines.sum()))
    recall = float(overlap / max(1, target_lines.sum()))
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    fake_to_target = mean_distance_to_mask(fake_lines, target_lines)
    target_to_fake = mean_distance_to_mask(target_lines, fake_lines)

    return {
        "mae": float(abs_error.mean()),
        "weighted_mae": float((abs_error * weights).sum() / weights.sum()),
        "rmse": float(np.sqrt(np.square(abs_error).mean())),
        "line_precision": precision,
        "line_recall": recall,
        "line_f1": f1,
        "fake_to_target_px": fake_to_target,
        "target_to_fake_px": target_to_fake,
        "chamfer_px": (fake_to_target + target_to_fake) / 2.0,
        "target_ink": float((1.0 - target).mean()),
        "fake_ink": float((1.0 - fake).mean()),
        "ink_abs_error": float(abs((1.0 - fake).mean() - (1.0 - target).mean())),
        "false_dark_bg": float(np.logical_and(fake_lines, ~target_lines).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dark-threshold", default=0.75, type=float)
    parser.add_argument("--line-weight", default=4.0, type=float)
    args = parser.parse_args()

    fake_paths = sorted(args.images_dir.glob("*_fake_B.png"))
    if not fake_paths:
        raise SystemExit(f"No *_fake_B.png files found in {args.images_dir}")

    rows = []
    for fake_path in fake_paths:
        stem = fake_path.name[: -len("_fake_B.png")]
        target_path = args.images_dir / f"{stem}_real_B.png"
        if not target_path.exists():
            continue
        rows.append({"name": stem, **evaluate_pair(load_gray(fake_path), load_gray(target_path), args.dark_threshold, args.line_weight)})

    if not rows:
        raise SystemExit("No matched fake/target pairs found")

    metric_names = [name for name in rows[0].keys() if name != "name"]
    summary = {name: float(np.mean([row[name] for row in rows])) for name in metric_names}
    summary["count"] = len(rows)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.with_suffix(".csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
