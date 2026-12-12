"""Measure whether image similarity can separate rice photos from other photos.

Read-only: it prints numbers and changes nothing.
"""
import argparse
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def images_in(folder):
    files = sorted(str(p) for p in Path(folder).rglob("*") if p.suffix.lower() in TYPES)
    if not files:
        raise SystemExit(f"No images found in: {folder}")
    return files


def embed(model, files):
    """Return one unit-length feature vector per image."""
    vectors = []
    for start in range(0, len(files), 32):
        batch = files[start:start + 32]
        vectors += [v.cpu().numpy() for v in model.embed(batch, imgsz=224, device="cpu", verbose=False)]
        print(f"\r  {start + len(batch)}/{len(files)}", end="", flush=True)
    print()
    matrix = np.stack(vectors)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def similarity(reference, queries, k=5):
    """Average cosine similarity to the k closest training photos."""
    scores = queries @ reference.T
    return np.sort(scores, axis=1)[:, -k:].mean(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(ROOT / "datasets" / "rice_classification_clean_v1"))
    parser.add_argument("--not-rice", required=True)
    parser.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    args = parser.parse_args()

    dataset = Path(args.dataset)
    groups = {name: images_in(dataset / name) for name in ("train", "val", "test")}
    groups["not rice"] = images_in(args.not_rice)

    model = YOLO(args.model)
    vectors = {}
    for name, files in groups.items():
        print(f"Reading {name} images")
        vectors[name] = embed(model, files)

    scores = {name: similarity(vectors["train"], vectors[name]) for name in ("val", "test", "not rice")}
    print("\nSimilarity (higher means more like the training photos)")
    for name, values in scores.items():
        print(f"{name:9s} count={len(values):4d} min={values.min():.3f} "
              f"median={np.median(values):.3f} max={values.max():.3f}")

    # The cut-off comes from validation photos only, then is checked on the others.
    cutoff = float(np.percentile(scores["val"], 1))
    print(f"\nCut-off (keeps 99% of validation rice photos): {cutoff:.3f}")
    print(f"Test rice wrongly rejected: {(scores['test'] < cutoff).sum()} of {len(scores['test'])}")
    print(f"Non-rice correctly rejected: {(scores['not rice'] < cutoff).sum()} of {len(scores['not rice'])}")
    print("Non-rice photos that got through:")
    for path, value in zip(groups["not rice"], scores["not rice"]):
        if value >= cutoff:
            print(f"  {value:.3f}  {Path(path).name}")


if __name__ == "__main__":
    main()
