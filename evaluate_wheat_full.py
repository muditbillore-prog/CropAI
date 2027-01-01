"""Evaluate the wheat classifier on the full test set."""
from pathlib import Path
from ultralytics import YOLO
from collections import Counter

MODEL_PATH = Path("runs/rice_classification/wheat_variety_clean_v1/weights/best.pt")
TEST_DIR = Path("datasets/wheat_classification_clean_v1/test")

model = YOLO(str(MODEL_PATH))

images = sorted(p for p in TEST_DIR.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
if not images:
    raise RuntimeError(f"No test images found in {TEST_DIR}")

unknown = {p.parent.name for p in images} - set(model.names.values())
if unknown:
    raise RuntimeError(f"Test folders not in model classes: {sorted(unknown)}")

correct = 0
total = len(images)
per_class_correct = {}
per_class_total = {}

for path in images:
    true_name = path.parent.name
    result = model.predict(source=str(path), imgsz=224, device="cpu", verbose=False)[0]
    pred_name = model.names[result.probs.top1]
    
    total += 1
    per_class_total[true_name] = per_class_total.get(true_name, 0) + 1
    if pred_name == true_name:
        correct += 1
        per_class_correct[true_name] = per_class_correct.get(true_name, 0) + 1

print(f"Wheat classifier evaluation")
print(f"Test images: {total}")
print(f"Overall accuracy: {correct}/{total} = {correct/total:.1%}")
print()
print("Per-variety accuracy:")
print("-" * 40)
for variety in sorted(per_class_total.keys()):
    c = per_class_correct.get(variety, 0)
    t = per_class_total[variety]
    print(f"  {variety:10s}: {c:3d}/{t:3d} = {c/t:.1%}")