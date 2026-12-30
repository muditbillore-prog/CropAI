"""Test wheat detector + classifier on any image."""
from pathlib import Path
from PIL import Image
from crops.wheat.classifier import WheatClassifier
from crops.wheat.detector import WheatDetector

# CHANGE THIS: Put your image path here
IMAGE_PATH = r"D:\cropdetectionAI\datasets\wheat_classification_clean_v1\train\G0\IMG_4700.JPG"

img = Image.open(IMAGE_PATH)

# Step 1: Wheat/not-wheat detector
det = WheatDetector()
det.load_model()
det.load_params()
prob = det.probability(img)
is_wheat = det.is_wheat(img)

print(f"Image: {IMAGE_PATH}")
print(f"Wheat probability: {prob:.3f}")
print(f"Is wheat: {is_wheat}")

# Step 2: If wheat, classify variety
if is_wheat:
    clf = WheatClassifier()
    clf.load_model()
    result = clf.predict(img)
    names = clf.get_classes()
    top = result.probs.top1
    conf = float(result.probs.data[top]) * 100
    print(f"\nPredicted wheat variety: {names[top]}")
    print(f"Confidence: {conf:.1f}%")
else:
    print("\nClassifier skipped — detector said this is NOT wheat")
