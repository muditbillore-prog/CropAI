from pathlib import Path
from PIL import Image
from crops.rice.classifier import RiceClassifier
from crops.rice.detector import RiceDetector

# ============================================
# CHANGE THIS: Put your image path here
# ============================================
IMAGE_PATH = r"D:\cropdetectionAI\datasets\rice_classification\test\bangar kadi\IMG_20251209_114154851.jpg"

img = Image.open(IMAGE_PATH)

# Step 1: Rice/not-rice detector
det = RiceDetector()
det.load_model()
det.load_params()
prob = det.probability(img)
is_rice = det.is_rice(img)

print(f"Image: {IMAGE_PATH}")
print(f"Rice probability: {prob:.3f}")
print(f"Is rice: {is_rice}")

# Step 2: If rice, classify
if is_rice:
    clf = RiceClassifier()
    clf.load_model()
    result = clf.predict(img)
    names = clf.get_classes()
    top = result.probs.top1
    conf = float(result.probs.data[top]) * 100
    print(f"Predicted variety: {names[top]}")
    print(f"Confidence: {conf:.1f}%")
else:
    print("Classifier skipped — detector said this is NOT rice")
