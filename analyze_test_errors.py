"""List the held-out test images that the trained rice classifier gets wrong.

Runs a model over the test split of a dataset the same way the dashboard does
(imgsz=224, CPU), prints per-class precision, recall, F1-score, a confusion
matrix, overall metrics, and the most common confusions, and saves every
misclassified image to a CSV (runs/ is git-ignored).
The defaults reproduce the original evaluation (models/best.pt on the v1 split).

Metric computation is shared with tests/test_evaluation_metrics.py through
evaluation_metrics.py so the logic is implemented once and tested once.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

from evaluation_metrics import compute_overall_metrics, compute_per_class_metrics

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

parser = argparse.ArgumentParser(description="List misclassified test images.")
parser.add_argument("--model", default="models/best.pt",
                    help="model weights, relative to the project folder (default: the deployed model)")
parser.add_argument("--dataset", default="rice_classification_clean_v1",
                    help="folder name under datasets/ (default: the original random split)")
parser.add_argument("--output", default="runs/test_misclassifications.csv",
                    help="CSV for the misclassified images, relative to the project folder")
args = parser.parse_args()

MODEL_PATH = PROJECT_ROOT / args.model
TEST_DIR = PROJECT_ROOT / "datasets" / args.dataset / "test"
OUTPUT_CSV = PROJECT_ROOT / args.output

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
if not TEST_DIR.is_dir():
    raise FileNotFoundError(f"Test dataset folder not found: {TEST_DIR}")

model = YOLO(str(MODEL_PATH))

images = sorted(
    p for p in TEST_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
)
if not images:
    raise RuntimeError(f"No test images found in {TEST_DIR}")

unknown = {p.parent.name for p in images} - set(model.names.values())
if unknown:
    raise RuntimeError(f"Test folders not in the model's classes: {sorted(unknown)}")

class_names = sorted(model.names.values())
class_to_idx = {name: i for i, name in enumerate(class_names)}
n_classes = len(class_names)

print(f"Model: {MODEL_PATH}")
print(f"Test set: {TEST_DIR}")
print(f"Running {len(images)} test images ...")
results = model.predict(
    source=[str(p) for p in images],
    imgsz=224, batch=8, device="cpu", stream=True, verbose=False,
)

errors = []
confusions = Counter()
confusion = [[0] * n_classes for _ in range(n_classes)]
top1_correct = top5_correct = processed = 0
true_labels = []
pred_labels = []
for path, result in zip(images, results):
    processed += 1
    true_name = path.parent.name
    true_idx = class_to_idx[true_name]
    values = result.probs.data
    order = values.argsort(descending=True).tolist()
    ranked = [model.names[i] for i in order]
    pred_name = ranked[0]
    pred_idx = class_to_idx[pred_name]
    true_rank = ranked.index(true_name) + 1
    top1_correct += int(true_rank == 1)
    top5_correct += int(true_rank <= 5)
    true_labels.append(true_name)
    pred_labels.append(pred_name)
    confusion[true_idx][pred_idx] += 1
    if true_rank != 1:
        confusions[(true_name, pred_name)] += 1
        errors.append({
            "image": path.relative_to(TEST_DIR).as_posix(),
            "true_variety": true_name,
            "predicted_variety": pred_name,
            "predicted_confidence_pct": round(float(values[order[0]]) * 100, 2),
            "true_variety_rank": true_rank,
            "true_variety_confidence_pct": round(float(values[order[true_rank - 1]]) * 100, 2),
        })

if processed != len(images):
    raise RuntimeError(f"Processed {processed} of {len(images)} images.")

per_class_metrics = compute_per_class_metrics(true_labels, pred_labels, class_names)
overall = compute_overall_metrics(per_class_metrics, n_classes)

print(f"\nImages: {processed}")
print(f"Classes: {n_classes}")
print(f"Top-1 correct: {top1_correct} ({top1_correct / processed:.2%})")
print(f"Top-5 correct: {top5_correct} ({top5_correct / processed:.2%})")
print(f"Misclassified: {len(errors)}")
print(f"\nOverall metrics:")
print(f"  Macro precision: {overall['macro_precision']:.4f}")
print(f"  Macro recall:    {overall['macro_recall']:.4f}")
print(f"  Macro F1:        {overall['macro_f1']:.4f}")
print(f"  Weighted precision: {overall['weighted_precision']:.4f}")
print(f"  Weighted recall:    {overall['weighted_recall']:.4f}")
print(f"  Weighted F1:        {overall['weighted_f1']:.4f}")

print(f"\nPer-class metrics (variety | precision | recall | f1 | support):")
for name in class_names:
    m = per_class_metrics[name]
    print(f"  {name:26} {m['precision']:.4f}   {m['recall']:.4f}   {m['f1']:.4f}   {m['support']}")

print(f"\nConfusion matrix (rows=true, columns=pred, top 10 classes by support):")
top_classes = sorted(class_names, key=lambda n: per_class_metrics[n]["support"], reverse=True)[:10]
header = "true\\pred".ljust(26) + "".join(f"{c[:12]:>12}" for c in top_classes)
print("  " + header)
for true_name in top_classes:
    row = f"  {true_name[:24]:<24}"
    for pred_name in top_classes:
        row += f"{confusion[class_to_idx[true_name]][class_to_idx[pred_name]]:>12}"
    print(row)
print(f"  (Full {n_classes}x{n_classes} matrix available in code.)")

weak = sorted(
    (per_class_metrics[c]["tp"] / per_class_metrics[c]["support"], c)
    for c in class_names if per_class_metrics[c]["tp"] < per_class_metrics[c]["support"]
)
print(f"\nVarieties with at least one error: {len(weak)} of {len(class_names)}")
for accuracy, name in weak:
    m = per_class_metrics[name]
    print(f"  {name:26} {m['tp']:3}/{m['support']:3} correct  ({accuracy:.0%})  "
          f"P={m['precision']:.2f} R={m['recall']:.2f} F1={m['f1']:.2f}")

print("\nMost common confusions (true -> predicted):")
for (true_name, predicted), count in confusions.most_common(10):
    print(f"  {true_name} -> {predicted}: {count}")

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
fields = ["image", "true_variety", "predicted_variety", "predicted_confidence_pct",
          "true_variety_rank", "true_variety_confidence_pct"]
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(errors)
print(f"\nSaved {len(errors)} rows to {OUTPUT_CSV.relative_to(PROJECT_ROOT).as_posix()}")