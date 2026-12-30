"""Build models/wheat_detector.npz — wheat/not-wheat detector.

Trains a logistic regression on features from models/best.pt:
- Positive class: wheat images from datasets/wheat_classification_clean_v1/train/
- Negative class: rice images from datasets/rice_classification_clean_v1/train/
"""

import argparse
import re
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from check_non_rice import embed, images_in
from cropai_helpers import fit_logistic

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Build wheat/not-wheat detector")
    parser.add_argument(
        "--wheat",
        default=str(ROOT / "datasets" / "wheat_classification_clean_v1" / "train"),
        help="folder with wheat training images",
    )
    parser.add_argument(
        "--not-wheat",
        default=str(ROOT / "datasets" / "rice_classification_clean_v1" / "train"),
        help="folder with non-wheat (rice) training images",
    )
    args = parser.parse_args()

    repeat = re.compile(r"\(\d+\)")
    wheat_files = [f for f in images_in(args.wheat) if not repeat.search(Path(f).name)]
    not_wheat_files = [f for f in images_in(args.not_wheat) if not repeat.search(Path(f).name)]

    print(f"Wheat images: {len(wheat_files)}")
    print(f"Not-wheat images: {len(not_wheat_files)}")

    model = YOLO(str(ROOT / "models" / "best.pt"))
    parts = {}
    for name, files in (("wheat", wheat_files), ("not wheat", not_wheat_files)):
        print(f"Reading {name}")
        parts[name] = embed(model, files)

    x = np.vstack([parts["wheat"], parts["not wheat"]])
    y = np.r_[np.ones(len(wheat_files)), np.zeros(len(not_wheat_files))]
    w = np.r_[np.ones(len(wheat_files)), np.ones(len(not_wheat_files))]

    mean, std, weights, bias = fit_logistic(x, y, w)
    output = ROOT / "models" / "wheat_detector.npz"
    np.savez_compressed(output, mean=mean, std=std, weights=weights, bias=bias)
    print(f"Saved {output.name} ({output.stat().st_size / 1000:.0f} KB)")


if __name__ == "__main__":
    main()