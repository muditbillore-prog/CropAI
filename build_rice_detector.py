"""Build models/rice_detector.npz, the small "rice / not rice" detector used by the dashboard.

Trains on rice photos (a sample of the dataset's training photos plus your own new
rice photos) against non-rice photos, using features from models/best.pt.
"""
import argparse
import random
import re
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from check_non_rice import embed, images_in
from cropai_helpers import fit_logistic

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-rice", required=True)
    parser.add_argument("--not-rice", required=True)
    parser.add_argument("--dataset", default=str(ROOT / "datasets" / "rice_classification_clean_v1"))
    args = parser.parse_args()

    repeat = re.compile(r"\(\d+\)")
    new_rice = [f for f in images_in(args.new_rice) if not repeat.search(Path(f).name)]
    not_rice = [f for f in images_in(args.not_rice) if not repeat.search(Path(f).name)]
    train_files = images_in(Path(args.dataset) / "train")
    dataset_rice = random.Random(0).sample(train_files, min(300, len(train_files)))

    model = YOLO(str(ROOT / "models" / "best.pt"))
    parts = {}
    for name, files in (("new rice", new_rice), ("not rice", not_rice), ("dataset rice", dataset_rice)):
        print(f"Reading {name}")
        parts[name] = embed(model, files)
    x = np.vstack([parts["new rice"], parts["dataset rice"], parts["not rice"]])
    y = np.r_[np.ones(len(new_rice) + len(dataset_rice)), np.zeros(len(not_rice))]
    # The dataset photos together count as much as the new rice photos.
    w = np.r_[np.ones(len(new_rice)), np.full(len(dataset_rice), len(new_rice) / len(dataset_rice)), np.ones(len(not_rice))]
    mean, std, weights, bias = fit_logistic(x, y, w)
    output = ROOT / "models" / "rice_detector.npz"
    np.savez_compressed(output, mean=mean, std=std, weights=weights, bias=bias)
    print(f"Saved {output.name} ({output.stat().st_size / 1000:.0f} KB) from {len(new_rice)} new rice, "
          f"{len(dataset_rice)} dataset rice, {len(not_rice)} non-rice photos")


if __name__ == "__main__":
    main()
