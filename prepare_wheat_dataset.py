"""Prepare the wheat seedlings dataset for training.
Creates a clean train/val/test split from the existing images.
"""
from pathlib import Path
import shutil
import random

SOURCE = Path("datasets/Seedlings/Seedlings/Seedlings")
OUTPUT = Path("datasets/wheat_classification_clean_v1")

# Source splits
SOURCE_TRAIN = SOURCE / "train_small"
SOURCE_VAL = SOURCE / "val_small"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def copy_split(source_dir, dest_dir):
    """Copy images from source to destination, organized by variety."""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for variety_dir in sorted(source_dir.iterdir()):
        if not variety_dir.is_dir():
            continue
        variety_name = variety_dir.name
        dest_variety = dest_dir / variety_name
        dest_variety.mkdir(parents=True, exist_ok=True)

        count = 0
        for img in variety_dir.iterdir():
            if img.suffix.lower() in IMAGE_EXTENSIONS:
                shutil.copy2(img, dest_variety / img.name)
                count += 1
        print(f"  {variety_name}: {count} images")
        total += count

    print(f"  Total: {total} images")
    return total


def main():
    print("Creating wheat dataset split...")
    print("=" * 50)

    print("\nCreating train split:")
    train_count = copy_split(SOURCE_TRAIN, OUTPUT / "train")

    print("\nCreating val split:")
    val_count = copy_split(SOURCE_VAL, OUTPUT / "val")

    # Split val into val and test (50/50)
    print("\nSplitting val into val/test:")
    val_dir = OUTPUT / "val"
    test_dir = OUTPUT / "test"
    test_dir.mkdir(parents=True, exist_ok=True)

    for variety_dir in sorted(val_dir.iterdir()):
        if not variety_dir.is_dir():
            continue
        variety_name = variety_dir.name
        dest_variety = test_dir / variety_name
        dest_variety.mkdir(parents=True, exist_ok=True)

        images = [f for f in variety_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
        random.shuffle(images)
        half = len(images) // 2

        moved = 0
        for img in images[half:]:
            shutil.move(str(img), str(dest_variety / img.name))
            moved += 1
        print(f"  {variety_name}: moved {moved} to test, {len(images) - moved} stayed in val")

    print("\nDone! Dataset structure:")
    for split in ["train", "val", "test"]:
        split_dir = OUTPUT / split
        if split_dir.exists():
            varieties = [d.name for d in split_dir.iterdir() if d.is_dir()]
            images = sum(len(list(d.iterdir())) for d in split_dir.iterdir() if d.is_dir())
            print(f"  {split}: {len(varieties)} varieties, {images} images")


if __name__ == "__main__":
    main()