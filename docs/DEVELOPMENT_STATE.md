# CropAI — Development State

Current development phase, completed work, pending work, and next steps. Updated at the end of every substantial session.

## Current Phase

**Phase 1 — Existing Rice Module Audit and Stabilisation** ✅ Complete  
**Phase 2 — CropAI Architecture (Modular Crop Foundation)** ✅ Complete

## Repository Snapshot

| Item | Value |
|------|-------|
| Branch | `main` |
| Commit | `4641418` — cleanup: remove unused YOLO import and path constants from app.py |
| Remote | `origin https://github.com/muditbillore-prog/CropAI.git` (up to date, pushed) |
| Other branch | `3d-view` at `fb76627` (stale, behind main) |
| Working tree | Clean relative to `origin/main`, 23 untracked experiment files remain |
| Last test run | 42 passed, 24 subtests passed (`.venv\Scripts\python.exe -m pytest tests/ -q`) |

## Completed Work

### Phase 1 — Documentation + Evaluation (Completed)

| Task | Status | Files |
|------|--------|-------|
| Project charter | ✅ Committed | `PROJECT_CHARTER.md` |
| Changelog | ✅ Committed | `CHANGELOG.md` |
| Project knowledge base | ✅ Committed | `docs/PROJECT_KNOWLEDGE.md` |
| Roadmap | ✅ Committed | `docs/ROADMAP.md` |
| Permanent agent instructions | ✅ Committed | `AGENTS.md` |
| Development state file | ✅ Committed | `docs/DEVELOPMENT_STATE.md` (this file) |
| Shared evaluation metrics module | ✅ Committed | `evaluation_metrics.py` |
| `analyze_test_errors.py` uses shared metrics | ✅ Committed | Updated to import from `evaluation_metrics.py` |
| Evaluation metrics unit tests | ✅ Committed | `tests/test_evaluation_metrics.py` (9 tests) |
| README test count corrected | ✅ Committed | `README.md` (33 → 42 tests) |
| Full test suite passes | ✅ Verified | 42 tests, 24 subtests |
| Honest confidence caveats in dashboard | ✅ Committed | `app.py` |
| Confidence UI commit pushed to GitHub | ✅ Committed | Push verified |

### Phase 2 — CropAI Architecture (Completed)

| Task | Status | Files |
|------|--------|-------|
| Extract rice classifier | ✅ Committed | `crops/rice/classifier.py` |
| Extract rice detector | ✅ Committed | `crops/rice/detector.py` |
| Create crop registry | ✅ Committed | `config/crop_registry.py` |
| Refactor app.py to use registry | ✅ Committed | `app.py` — uses `get_crop_config()` |
| Add crop selector in sidebar | ✅ Committed | `app.py` — `st.selectbox("Select crop", ...)` |
| Clean up unused imports | ✅ Committed | `app.py` — removed `YOLO`, `MODEL_PATH`, `DETECTOR_PATH` |
| Full test suite passes | ✅ Verified | 42 tests, 24 subtests |

### Pre-Existing (Committed to main)

- Streamlit dashboard with 4 pages (`app.py`)
- YOLO11n rice classifier, 33 varieties (`models/best.pt`)
- Rice/not-rice detector (`models/rice_detector.npz`)
- Dataset cleaning and splitting scripts
- Time-ordered split script (`make_time_ordered_split.py`)
- Model training and evaluation scripts
- 33 unit tests across 6 test files
- GitHub Actions CI (Python 3.12, CPU-only PyTorch)
- Model documentation (`docs/MODEL_DOCUMENTATION.md`)

## Pending Work

### Remaining (Owner Approval Required)

| Task | Details |
|------|---------|
| Commit or clean up untracked experiment files | 23 files in working directory not committed (see `docs/PROJECT_KNOWLEDGE.md` for full list and per-file audit) |
| Resolve `3d-view` branch divergence | Branch is stale behind main; uses old similarity check instead of trained detector |

### Phase 3 — First Additional Crop (Wheat) — Not Started

| Task | Details |
|------|---------|
| Search for wheat variety datasets | Mendeley Data, Kaggle, ICAR, agricultural research institutes |
| Assess licensing | CC BY or similar required |
| Assess image count per class, balance, quality | Environmental diversity, geographic diversity, growth-stage diversity |
| Check for duplicate and near-duplicate images | — |
| Prepare a dataset plan document | — |
| Train and evaluate only if sufficient data passes quality checks | — |

## Known Problems

| Problem | Severity | Notes |
|---------|----------|-------|
| Deployed model from overstated split | Medium | `models/best.pt` (99.07% Top-1) is deployed; time-ordered model (83.33% Top-1) is not deployed |
| No independent real-world test set | High | Both evaluations use same-sitting photos; no data from other days, fields, cameras, lighting |
| Five varieties systematically confused | Medium | bhujni→gobind bhog, laisiring→mega dambru, nua dhusri→bhata mali, radha jugal→mega dambru, nua kalajeera→nallu kondam. Cause not established. |
| Rice/not-rice detector on small samples | Medium | 300 dataset + 44 new rice + 94 non-rice photos from few photographers; may block aerial footage |
| Untracked experiment files | Low | 23 files clutter working directory; some duplicate committed functionality |
| `3d-view` branch stale | Low | Behind main on rice detector subsystem |

## Latest Test Results

```
.venv\Scripts\python.exe -m pytest tests/ -q
42 passed, 24 subtests passed
```

Test files:
- `tests/test_maturity.py` — maturity calculation
- `tests/test_model_smoke.py` — trained model (33 classes, probabilities, top-5, deterministic)
- `tests/test_time_split.py` — time-ordered split planner
- `tests/test_low_confidence.py` — low-confidence rule (90% threshold)
- `tests/test_image_loading.py` — image upload handling
- `tests/test_rice_check.py` — rice/not-rice detector math
- `tests/test_evaluation_metrics.py` — per-class precision/recall/F1 (9 tests)

## Next Recommended Engineering Task

**Phase 3 — Wheat Dataset Investigation**

1. Search for wheat variety datasets (Mendeley Data, Kaggle, ICAR, agricultural research institutes)
2. Assess licensing (CC BY or similar required)
3. Assess image count per class, class balance, quality, environmental diversity, geographic diversity, growth-stage diversity
4. Check for duplicate and near-duplicate images
5. Prepare a dataset plan document

Do not train a wheat model until dataset quality is verified.

## Important Constraints

- Do not modify model weights, dataset, or Streamlit interface behavior without approval.
- Do not train new models without owner approval.
- Do not stage or commit the 23 pre-existing untracked experiment files without owner approval.
- Never force-push or reset remote history.