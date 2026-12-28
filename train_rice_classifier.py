import argparse
from pathlib import Path
from ultralytics import YOLO

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description="Train the CropAI crop classifier.")
parser.add_argument("--dataset", default="rice_classification_clean_v1",
                    help="folder name under datasets/ (default: rice_classification_clean_v1)")
parser.add_argument("--run-name", default="rice_variety_clean_v1",
                    help="name of the new training run under runs/rice_classification/")
parser.add_argument("--num-classes", type=int, default=None,
                    help="expected number of classes (default: auto-detect from dataset)")
args = parser.parse_args()

DATASET_DIR = PROJECT_ROOT / "datasets" / args.dataset
PROJECT_DIR = PROJECT_ROOT / "runs" / "rice_classification"

RUN_NAME = args.run_name

# Safety checks
for split in ("train", "val", "test"):
    if not (DATASET_DIR / split).is_dir():
        raise FileNotFoundError(
            f"Missing {split} folder: {DATASET_DIR / split}"
        )

def get_classes(split):
    return {
        p.name for p in (DATASET_DIR / split).iterdir()
        if p.is_dir()
    }

train_classes = get_classes("train")
val_classes = get_classes("val")
test_classes = get_classes("test")

if not train_classes:
    raise RuntimeError("No training classes found.")

if train_classes != val_classes or train_classes != test_classes:
    raise RuntimeError("Train/val/test class folders do not match.")

if args.num_classes is not None and len(train_classes) != args.num_classes:
    raise RuntimeError(
        f"Expected {args.num_classes} classes, found {len(train_classes)}."
    )

# Protect existing training results
run_dir = PROJECT_DIR / RUN_NAME

if run_dir.exists():
    raise FileExistsError(
        f"Training output already exists: {run_dir}\n"
        "Choose a new RUN_NAME to protect previous results."
    )

print("Dataset:", DATASET_DIR)
print("Crop varieties:", len(train_classes))
print("Loading pretrained classification model...")

model = YOLO("yolo11n-cls.pt")

print("\nStarting clean crop variety training on CPU...")
print("Old model weights will not be overwritten.")

model.train(
    data=str(DATASET_DIR),
    epochs=20,
    imgsz=224,
    batch=8,
    device="cpu",
    workers=0,
    patience=5,
    project=str(PROJECT_DIR),
    name=RUN_NAME,
    seed=42,
    plots=True,
    exist_ok=False,
)

best_model = run_dir / "weights" / "best.pt"

print("\nTraining finished!")
print("Best model:", best_model)
print("Training results:", run_dir)