"""Build models/rice_reference.npz, which the dashboard uses to reject unrelated pictures.

It stores one feature vector per training photo (not the photos) and a cut-off
chosen from the validation photos.
"""
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from check_non_rice import embed, images_in, similarity

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets" / "rice_classification_clean_v1"
OUTPUT = ROOT / "models" / "rice_reference.npz"


def main():
    model = YOLO(str(ROOT / "models" / "best.pt"))
    print("Reading train images")
    train = embed(model, images_in(DATASET / "train")).astype(np.float16)
    print("Reading val images")
    val = embed(model, images_in(DATASET / "val"))
    cutoff = float(np.percentile(similarity(train.astype(np.float32), val), 1))
    np.savez_compressed(OUTPUT, features=train, cutoff=cutoff)
    print(f"Saved {OUTPUT.name}: {len(train)} photos, cut-off {cutoff:.3f}, "
          f"{OUTPUT.stat().st_size / 1_000_000:.1f} MB")


if __name__ == "__main__":
    main()
