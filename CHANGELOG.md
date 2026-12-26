# CropAI — Changelog

All notable changes to the CropAI project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/), and this project adheres to semantic versioning where applicable.

## [Unreleased]

### Phase 1 — Rice Module Stabilisation and Documentation Foundation (in progress)

- Added `PROJECT_CHARTER.md` — project vision, goals, scope, and principles.
- Added `CHANGELOG.md` — this file.
- Added `docs/PROJECT_KNOWLEDGE.md` — current architecture, files, implementation status, and decisions.
- Added `docs/ROADMAP.md` — planned development phases and progress.
- Added `evaluation_metrics.py` — shared per-class precision, recall, F1-score, and macro/weighted average computation.
- Updated `analyze_test_errors.py` to use shared metric functions from `evaluation_metrics.py`.
- Updated `tests/test_evaluation_metrics.py` to test the shared metric functions.

## [v0.1.0] — 2026-12-16 (HEAD: commit 03ba055)

### Added

- Complete Streamlit dashboard (`app.py`) with 4 pages: Farm Overview, Video Analysis, Rice Variety AI, About CropAI.
- Trained rice variety classifier (`models/best.pt`) — YOLO11n classification, 33 rice varieties.
- Rice/not-rice detector (`models/rice_detector.npz`) — trained logistic regression on features from `models/best.pt`.
- `build_rice_detector.py` — script to train the rice/not-rice detector.
- `cropai_helpers.py` — testable helpers: `calculate_maturity`, `count_low_confidence`, `load_uploaded_image`, `fit_logistic`, `rice_probability`, `rice_similarity`.
- `cropai_3d.py` and `cropai_3d.html` — animated Three.js 3D background showing video frames and maturity progress.
- `.streamlit/config.toml` — Streamlit dark theme configuration.
- `requirements.txt` — Streamlit 1.66.0, Ultralytics 8.4.183, OpenCV 5.0.0.93, Pandas 3.0.6, Pillow 12.3.0.
- `.gitignore` — excludes Python caches, virtual environments, datasets, runs, reports.
- `LICENSE` — MIT License.

### Training and Evaluation Scripts

- `train_rice_classifier.py` — trains YOLO11n classifier (20 epochs, imgsz 224, batch 8, CPU, seed 42, patience 5).
- `evaluate_rice_classifier.py` — evaluates a model on a test split (Top-1, Top-5 accuracy).
- `clean_rice_dataset.py` — removes duplicates and conflicting labels, creates v1 random split.
- `make_time_ordered_split.py` — builds v2 time-ordered split to reduce train/test overlap.
- `check_split_leakage.py` — measures train/test image similarity via difference hash.
- `analyze_test_errors.py` — per-variety accuracy, most common confusions, misclassified image list.
- `analyze_confidence.py` — accuracy by confidence level, threshold analysis.
- `compare_models_on_video.py` — compares two models on video frames (agreement and confidence).
- `build_rice_detector.py` — trains rice/not-rice logistic regression detector.
- `check_non_rice.py` — feature extraction helpers used by the detector builder.
- `audit_original_dataset.py` — audits raw dataset for duplicates and conflicting labels.
- `validate_clean_dataset.py` — validates cleaned dataset integrity.

### Tests

- `tests/test_maturity.py` — maturity calculation: stage boundaries, future/past dates, decimal durations.
- `tests/test_model_smoke.py` — trained model: 33 classes, valid probabilities, consistent top-5, small/non-square images, deterministic predictions.
- `tests/test_time_split.py` — time-ordered split planner: block sizes, no shared seconds, deterministic output.
- `tests/test_low_confidence.py` — low-confidence rule: 90% boundary, empty input, custom thresholds.
- `tests/test_image_loading.py` — opening uploaded images: colour/grayscale, errors for text/empty/truncated files.
- `tests/test_rice_check.py` — rice/not-rice detector: learning two groups, ignoring feature scale.
- `tests/test_evaluation_metrics.py` — per-class precision, recall, F1-score, macro/weighted averages.
- Total: 33 tests on the committed baseline (6 files) plus 9 new tests in `tests/test_evaluation_metrics.py` (42 total in the working tree).

### Documentation

- `README.md` — project overview, features, setup, evaluation results, limitations.
- `docs/MODEL_DOCUMENTATION.md` — dataset details, training configuration, evaluation results, limitations, future improvements.

### CI

- `.github/workflows/tests.yml` — GitHub Actions: runs unit tests on every push/PR, Python 3.12, CPU-only PyTorch.

## Evaluation Results (as documented)

| Evaluation | Model | Test Images | Top-1 | Top-5 |
|------------|-------|-------------|-------|-------|
| Random split (original) | `models/best.pt` (deployed) | 324 | 99.07% | 100.00% |
| Time-ordered (stricter) | time-ordered model (not deployed) | 288 | 83.33% | 94.44% |

**Note:** The random-split result overstates real-world performance because 193 of 324 test images have a near-identical training image. The time-ordered result is the more realistic estimate but still uses photos from the same sittings as training.

## Repository Structure (committed files)

```
.github/workflows/tests.yml
.gitignore
.streamlit/config.toml
LICENSE
README.md
PROJECT_CHARTER.md
CHANGELOG.md
analyze_confidence.py
analyze_test_errors.py
app.py
audit_original_dataset.py
build_rice_detector.py
check_non_rice.py
check_split_leakage.py
evaluation_metrics.py
clean_rice_dataset.py
compare_models_on_video.py
cropai_3d.html
cropai_3d.py
cropai_helpers.py
docs/MODEL_DOCUMENTATION.md
docs/PROJECT_KNOWLEDGE.md
docs/ROADMAP.md
docs/images/confusion_matrix_test.png
docs/images/confusion_matrix_test_time_split.png
docs/images/dashboard_rice_page.png
docs/images/dashboard_video_page.png
evaluate_rice_classifier.py
make_time_ordered_split.py
models/best.pt
models/rice_detector.npz
requirements.txt
tests/test_image_loading.py
tests/test_low_confidence.py
tests/test_maturity.py
tests/test_model_smoke.py
tests/test_rice_check.py
tests/test_time_split.py
train_rice_classifier.py
validate_clean_dataset.py
```

---

*Update this file with every meaningful change. Describe what changed, why, and the impact on users.*