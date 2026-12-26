# CropAI — Project Knowledge

Current architecture, files, implementation status, and important decisions.

Source of truth: the actual committed code in the `main` branch of the repository.

## 1. Current Architecture

### High-Level Layout

```
CropAI/
├── app.py                          # Main Streamlit dashboard (entry point)
├── cropai_helpers.py               # Shared helpers (maturity, confidence, image loading, rice detector math)
├── cropai_3d.py                    # 3D background builder (Python)
├── cropai_3d.html                  # Three.js 3D scene template
├── .streamlit/config.toml          # Streamlit theme configuration
├── requirements.txt                # Python dependencies
├── models/best.pt                  # Deployed YOLO11n rice classifier (33 classes)
├── models/rice_detector.npz        # Trained rice/not-rice logistic regression detector
├── build_rice_detector.py          # Trains the rice/not-rice detector
├── check_non_rice.py               # Feature extraction helpers (embed, similarity)
├── evaluation_metrics.py           # Shared per-class precision, recall, F1-score computation
├── train_rice_classifier.py        # Trains the variety classifier
├── evaluate_rice_classifier.py     # Evaluates a model on a test split
├── analyze_test_errors.py          # Per-variety error analysis, confusions
├── analyze_confidence.py           # Confidence calibration (accuracy by confidence band)
├── compare_models_on_video.py      # Compares two models on video frames
├── clean_rice_dataset.py           # Dataset cleaning + v1 random split
├── make_time_ordered_split.py      # v2 time-ordered split
├── check_split_leakage.py          # Train/test similarity measurement
├── audit_original_dataset.py       # Raw dataset audit
├── validate_clean_dataset.py       # Cleaned dataset validation
├── tests/                          # 33 unit tests on committed baseline (6 files) + 9 new tests (42 total in working tree)
├── docs/                           # Documentation
├── .github/workflows/tests.yml     # CI workflow
└── LICENSE                         # MIT License
```

### Data Flow (Dashboard)

1. **Image upload** → `load_uploaded_image()` → PIL RGB image.
2. **Rice/not-rice check** → `model.embed()` → `rice_probability()` → block if probability < 0.5 (unless user opts in via checkbox).
3. **Classification** → `model.predict(source=image, imgsz=224, device="cpu")` → top-5 varieties + confidence scores.
4. **Maturity** → `calculate_maturity(planting_date, crop_duration)` → maturity date, days remaining, growth stage, progress (0–1).
5. **Report** → CSV download with predictions + maturity info.

### Video Analysis Flow

1. Video upload (MP4/AVI/MOV/MKV) → `cv2.VideoCapture`.
2. Metadata read (frame count, FPS, resolution, duration).
3. Frames sampled at evenly spaced timestamps.
4. Each frame: rice/not-rice check → classification (if familiar or user opts in).
5. Results: per-frame predictions, top-5, confidence, low-confidence metric, CSV report.
6. 3D background updated with frame thumbnails and maturity progress.

## 2. Model Details (Verified)

### `models/best.pt`

- **Architecture:** YOLO11n Classification (Ultralytics).
- **Classes:** 33 rice varieties.
- **Training:** 20 epochs, imgsz 224, batch 8, CPU, seed 42, patience 5; early stopping at epoch 12.
- **Validation (v1 random split):** Top-1 99.669%, Top-5 100%.
- **Deployed on dashboard:** Yes.
- **Note:** Trained on the v1 random split. The 99.07% test result is acknowledged in documentation as overstated due to train/test overlap (near-identical photos from the same sittings).

### 33 Rice Variety Classes

bangar kadi, bangur golab, basfol, bhapuri, bhata mali, bhujni, chetan, dudheswar, ellapo pui sented, gobind bhog, gori kalpi, jubraj, kabiraj fal, kadheer, kirshna ushi, kollab, kujiputliya, laisiring, lusri, maharaj, manipuri black aromatic, mega dambru, nallu kondam, nua acharmati, nua dhusri, nua kalajeera, pimpudi basa, posidi, radha jugal, ramrekha, sona khir, thoyamalli, tonagapu samba.

### `models/rice_detector.npz`

- **Type:** Trained logistic regression (numpy) on features from `models/best.pt`.
- **Training data:** 300 dataset rice photos + 44 downloaded rice photos + 94 downloaded non-rice photos (small samples from a few photographers).
- **Performance (documented):** accepted 43 of 44 unseen rice photos, rejected 87 of 94 unseen non-rice photos. Treat as a first estimate.
- **Used by dashboard:** Yes — blocks unfamiliar pictures unless user opts in.

## 3. Implementation Status

### Fully Implemented

| Feature | File(s) | Status |
|---------|---------|--------|
| Rice variety classification (33 classes) | `app.py`, `models/best.pt` | ✅ Implemented |
| Top-5 predictions with confidence | `app.py` | ✅ Implemented |
| Crop maturity estimation | `cropai_helpers.py` (`calculate_maturity`) | ✅ Implemented |
| Rice/not-rice detection | `models/rice_detector.npz`, `build_rice_detector.py` | ✅ Implemented (v2) |
| Low-confidence warnings (< 90%) | `cropai_helpers.py` (`count_low_confidence`), `app.py` | ✅ Implemented |
| Clear error messages for unreadable images | `cropai_helpers.py` (`load_uploaded_image`) | ✅ Implemented |
| CSV report generation | `app.py` | ✅ Implemented |
| Video analysis (sampled frames) | `app.py` | ✅ Implemented |
| 3D animated background | `cropai_3d.py`, `cropai_3d.html` | ✅ Implemented |
| Unit tests (42 tests, all passing: 33 committed + 9 new) | `tests/` | ✅ Implemented |
| CI pipeline (GitHub Actions) | `.github/workflows/tests.yml` | ✅ Implemented |
| Model documentation | `docs/MODEL_DOCUMENTATION.md` | ✅ Implemented |

### Partially Implemented

| Feature | File(s) | Status | Notes |
|---------|---------|--------|-------|
| Time-ordered model deployment | `make_time_ordered_split.py`, `train_rice_classifier.py` | ⚠️ Partially | Model trained and evaluated (83.33% Top-1) but not deployed. Dashboard still uses `models/best.pt` from v1 split. |
| Rice/not-rice detector generalisation | `build_rice_detector.py` | ⚠️ Partially | Trained on small samples. May block aerial footage. |

### Experimental / Untracked

The following 23 files exist in the working directory but are **not committed** to Git. See Step 3 of the sprint plan for the individual audit:

`Cropdetection.txt`, `__init__.py`, `app_backup_before_rice_ai.py`, `app_before_video_maturity.py`, `appbackup.py`, `bus.jpg`, `check_dataset_counts.py`, `check_duplicates.py`, `cropai_models/`, `inspect_duplicate_groups.py`, `lusri_test_contact_sheet.jpg`, `make_conflict_contact_sheet.py`, `predict_rice.py`, `prepare_dataset.py`, `rice_classifier.py`, `score_folders.py`, `score_video.py`, `test_ai.py`, `test_prediction_ui.py`, `test_rice_module.py`, `try_rice_detector.py`, `yolo11n-cls.pt`, `yolo11n.pt`.

Plus new files from this sprint not yet committed:
`PROJECT_CHARTER.md`, `CHANGELOG.md`, `docs/PROJECT_KNOWLEDGE.md`, `docs/ROADMAP.md`, `evaluation_metrics.py`, `tests/test_evaluation_metrics.py`.

**Committed to `main` (tracked by Git):** All files in Section 1 architecture, plus `models/best.pt`, `models/rice_detector.npz`, `README.md`, `docs/MODEL_DOCUMENTATION.md`, `docs/images/`, `.github/workflows/tests.yml`, `.gitignore`, `.streamlit/config.toml`, `LICENSE`, `requirements.txt`.

### Not Implemented (Planned / Future)

| Feature | Status |
|---------|--------|
| Wheat identification | 📋 Planned (Phase 3) |
| Maize identification | 📋 Planned (Phase 4) |
| Crop health / disease detection | 📋 Planned (Phase 5) |
| Growth-stage detection from image | 📋 Planned |
| Field-level monitoring | 📋 Planned (Phase 6) |
| Drone image integration | 📋 Planned (Phase 6) |
| Multi-crop modular architecture | 📋 Planned (Phase 2) |
| Per-class precision/recall/F1 reporting | ✅ Implemented (`evaluation_metrics.py`, used by `analyze_test_errors.py` and `tests/test_evaluation_metrics.py`) |

### Blocked by Missing Data or Validation

| Item | Blocker |
|------|---------|
| Wheat dataset | No dataset examined yet. Must verify availability, licensing, quality before training. |
| Maize dataset | No dataset examined yet. Must verify availability, licensing, quality before training. |
| Independent real-world test set | No labelled test data from different days, fields, cameras, or lighting. |
| Time-ordered model deployment | Model trained and evaluated but not yet approved for deployment. |

## 4. Important Decisions

1. **Deployed model is `models/best.pt` (v1 random split).** The time-ordered model (83.33% Top-1) was trained and evaluated but is not deployed. Do not replace until properly evaluated and approved.

2. **Rice/not-rice detector v2 replaced the similarity check.** The original similarity-based check (`build_rice_reference.py`, `models/rice_reference.npz`) rejected all 52 new rice photos and was replaced by the trained logistic regression detector on 2026-12-16 (commit `589e65e`).

3. **Separate crop-specific models preferred over one monolithic model.** The rice model should not be forced to classify crops it was never trained on. Future crops (wheat, maize) will have their own classifiers and detectors.

4. **Maturity estimation is date-based, not image-based.** `calculate_maturity()` uses planting date + crop duration. Growth stage is inferred from elapsed time, not detected from the image.

5. **Video analysis works on sampled frames, not field-level survey.** The dashboard explicitly states this limitation. Aerial footage predictions are unreliable (deployed model vs time-ordered model agreed on only 8 of 30 frames).

## 5. Known Limitations (Documented)

- Classification predicts rice variety; does not identify individual plants.
- No crop disease diagnosis or validated crop-health score.
- Video analysis works on sampled frames; not field-level monitoring.
- Aerial footage variety predictions are unreliable.
- Confidence scores are model estimates, not guarantees.
- Original 99.07% result overstates real-world performance (train/test overlap).
- Time-ordered result (83.33% Top-1) still uses same-sitting photos; not independent.
- Time-ordered test set has as few as 5 images per variety; statistically noisy.
- Rice/not-rice detector trained on small samples from few photographers; may block aerial footage.
- Five varieties systematically confused (bhujni→gobind bhog, laisiring→mega dambru, nua dhusri→bhata mali, radha jugal→mega dambru, nua kalajeera→nallu kondam). Cause not established.

## 6. Configuration

### `requirements.txt`

```
streamlit==1.66.0
ultralytics==8.4.183
opencv-python==5.0.0.93
pandas==3.0.6
Pillow==12.3.0
```

### Training Parameters (`train_rice_classifier.py`)

| Parameter | Value |
|-----------|-------|
| Model | YOLO11n Classification (`yolo11n-cls.pt` pretrained) |
| Epochs | 20 (early stopping, patience 5) |
| Image size | 224 × 224 |
| Batch size | 8 |
| Device | CPU |
| Workers | 0 |
| Random seed | 42 |

### Evaluation Parameters (`evaluate_rice_classifier.py`)

| Parameter | Value |
|-----------|-------|
| Image size | 224 × 224 |
| Batch size | 8 |
| Device | CPU |
| Workers | 0 |

### Maturity Stage Boundaries (`calculate_maturity`)

| Progress Range | Stage |
|----------------|-------|
| < 0.15 | Early establishment |
| 0.15 – 0.60 | Vegetative growth |
| 0.60 – 0.80 | Reproductive growth |
| 0.80 – 1.0 | Ripening / grain filling |
| ≥ 1.0 | Expected maturity window reached |

### Low-Confidence Threshold

- Default: 90%.
- Configurable via `count_low_confidence(confidences_pct, threshold=90.0)`.

### Rice/Not-Rice Detector Threshold

- Default: 0.5 probability.
- Images below threshold are blocked unless user opts in.

---

*Update this document when architecture, files, or implementation status change.*