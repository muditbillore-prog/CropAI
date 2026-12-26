# CropAI — AI-Based Crop Identification and Farm Analysis

[![tests](https://github.com/muditbillore-prog/CropAI/actions/workflows/tests.yml/badge.svg)](https://github.com/muditbillore-prog/CropAI/actions/workflows/tests.yml)

CropAI is an AI-powered application developed to explore rice variety identification using image classification and video analysis.

The project combines computer vision, deep learning and a Streamlit-based interface to process uploaded farm images and videos.

## Project Overview

The application is designed to:
- Identify rice varieties from uploaded images.
- Analyse uploaded farm videos using sampled frames.
- Generate prediction summaries and downloadable CSV reports.
- Display model confidence scores for predicted rice varieties.
- Plan crop maturity from a planting date and expected duration.
- Warn when a prediction has low confidence, or when an image or video frame cannot be read.
- Block predictions for pictures that look unlike the training photos, with an option to show them anyway.
- Present the dashboard with an animated 3D background (Three.js, loaded from a CDN).

## Dashboard

The two analysis pages as they open, with nothing uploaded. The Rice Variety AI page identifies a likely variety from an uploaded image and estimates a crop maturity timeline; the Farm Video Analysis page classifies sampled video frames and estimates maturity from a planting date.

![Rice Variety AI page](docs/images/dashboard_rice_page.png)

![Farm Video Analysis page](docs/images/dashboard_video_page.png)

## Technology Stack

- Python
- Streamlit
- Ultralytics YOLO
- OpenCV
- Pandas
- Pillow

## Current Model

The project uses a YOLO11n classification model (`models/best.pt`, about 3.2 MB) covering 33 rice variety classes.

## Unrelated Picture Check

The model only knows 33 rice varieties, so on its own it names one for any picture. Before predicting, the dashboard runs a small "rice / not rice" detector (`models/rice_detector.npz`, a logistic regression on features from the rice model) and blocks pictures it judges not to be rice. The user can tick a box to see the result anyway, marked as unreliable.

An earlier check that only compared pictures with the training photos failed: it rejected all 52 new rice photos downloaded from other sources, and rejected non-rice photos too, because it recognised the dataset's photo style, not rice. The trained detector uses 300 dataset photos plus 44 downloaded rice photos against 94 downloaded non-rice photos (free Unsplash photos, not included in this repository). Tested with photographers kept apart between training and testing, it accepted 43 of 44 unseen rice photos and rejected 87 of 94 unseen non-rice photos. These are small samples from a few photographers, so treat them as a first estimate. The detector was trained on close-up and ground-level photos and may block aerial footage; the box shows the results anyway.

## Run Locally

Developed and tested on Windows 11 with Python 3.12.10. The trained model is included in the repository, so no training is needed to run the app.

    git clone https://github.com/muditbillore-prog/CropAI.git
    cd CropAI
    python -m venv .venv
    source .venv/Scripts/activate      # Git Bash on Windows
    pip install -r requirements.txt
    streamlit run app.py

On Linux or macOS, activate the environment with `source .venv/bin/activate` instead. The training dataset is not included in this repository.

## Testing

The repository has 42 automated tests across 7 test files, run with `python -m unittest discover -s tests`. GitHub Actions runs them on a clean Ubuntu machine on every push to `main` and on every pull request.

| File | What it covers |
| --- | --- |
| `tests/test_maturity.py` | The crop-maturity calculation: stage boundaries, future and past planting dates, decimal durations and the duration limits of the dashboard |
| `tests/test_model_smoke.py` | The trained model: 33 classes, valid probabilities, a consistent top-5 list, small and non-square images, repeatable predictions |
| `tests/test_time_split.py` | The time-ordered split planner: block sizes, no second shared between train, validation and test, deterministic output |
| `tests/test_low_confidence.py` | The dashboard's low-confidence rule: the 90% boundary, empty input and custom thresholds |
| `tests/test_image_loading.py` | Opening uploaded images: colour and grayscale photos, and clear errors for text, empty and truncated files |
| `tests/test_rice_check.py` | The rice / not rice detector: learning two groups and ignoring the scale of the features |
| `tests/test_evaluation_metrics.py` | Per-class precision, recall, F1-score, and macro/weighted average computation |

The tests use synthetic data, so they need neither the dataset nor a GPU. The model test loads the `models/best.pt` included in the repository.

## Evaluation Results

Two evaluations are reported. The second is stricter and is the more realistic estimate; the first is kept because it is how the deployed model was originally measured.

| Evaluation | Model | Test images | Top-1 | Top-5 |
| --- | --- | ---: | ---: | ---: |
| Random split (original) | `models/best.pt` (used by the dashboard) | 324 | 99.07% | 100.00% |
| Time-ordered split (stricter) | model trained on the time-ordered split | 288 | 83.33% | 94.44% |

**Why the first number is misleading.** Each variety was photographed in one short sitting and the original split was random. A similarity check (64-bit difference hash) found that 193 of the 324 test images have a near-identical training image of the same variety. Accuracy was 100% on the 304 test images with a close training neighbour (hash distance up to 15) and 85% (17 of 20) on the 20 distinct ones, so 99.07% overstates how well the model handles photos it has not effectively seen.

**The stricter split.** `make_time_ordered_split.py` sorts each variety's images by the capture time in the file name and cuts them into consecutive train, validation and test blocks, dropping a few images (a buffer of 6) between blocks. Test images with a near-identical training image fall from 193 of 324 to 34 of 288. A model trained on this split scores 87.0% Top-1 on validation and 83.33% on the test set. Errors are concentrated: 23 of the 33 varieties are classified perfectly, and five varieties account for 37 of the 48 test errors, each of them predicted almost entirely as one other variety (see docs/MODEL_DOCUMENTATION.md).

**What this still does not show.** Both evaluations use photos from the same sittings as the training photos, so neither measures performance on other days, fields, cameras or lighting. A truly independent test would need new photographs. The 288-image test set gives roughly ±4 percentage points of uncertainty if images were independent, which they are not, so the real uncertainty is larger, and some varieties have as few as 5 test images.

![Normalized confusion matrix on the time-ordered test set](docs/images/confusion_matrix_test_time_split.png)

Full methodology, the overlap analysis and the training configuration are in [docs/MODEL_DOCUMENTATION.md](docs/MODEL_DOCUMENTATION.md). To reproduce, with the dataset available locally:

    python evaluate_rice_classifier.py
    python check_split_leakage.py
    python make_time_ordered_split.py --buffer 6 --write
    python train_rice_classifier.py --dataset rice_classification_time_split_v2 --run-name rice_variety_time_split_v2
    python evaluate_rice_classifier.py --model runs/rice_classification/rice_variety_time_split_v2/weights/best.pt --dataset rice_classification_time_split_v2

## Limitations

- CropAI classifies the rice variety shown in an image. It does not detect individual plants.
- It does not diagnose crop disease or provide a validated crop-health score.
- Video analysis works on sampled frames and is not a field-level survey. On aerial footage the variety predictions are unreliable: the deployed model and the time-ordered model agreed on only 8 of 30 sampled frames, and almost every frame was below 90% confidence.
- Each variety was photographed in one short sitting, so all reported accuracy measures performance on similar photos, not on other fields, cameras, lighting or growth stages. The original 99.07% result also overlaps with the training photos; see Evaluation Results.
- Model confidence scores are predictions, not guarantees of real-world accuracy.

## Dataset Credit

sethy, PRABIRA; Pamirelli, Ranjith (2026), "Primitive Indian Paddy On-Field Images", Mendeley Data, V1, [doi: 10.17632/jthrm4mj5r.1](https://doi.org/10.17632/jthrm4mj5r.1), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Changes made to the data:** images with conflicting variety labels and duplicate copies were removed, and the rest were split into training, validation and test sets. The photos themselves are not included in this repository. `models/best.pt` was trained on them, and `models/rice_detector.npz` is a small classifier trained on features of those photos and of other downloaded photos.

## License

The code in this repository is released under the [MIT License](LICENSE). The dataset is by its own authors under CC BY 4.0; see Dataset Credit.

## Development Status

CropAI is under active development. This repository documents the project's implementation, model integration, evaluation and improvements progressively.
