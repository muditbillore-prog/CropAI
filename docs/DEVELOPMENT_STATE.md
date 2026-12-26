# CropAI — Development State

Current development phase, completed work, pending work, and next steps. Updated at the end of every substantial session.

## Current Phase

**Phase 1 — Existing Rice Module Audit and Stabilisation** (in progress)

## Repository Snapshot

| Item | Value |
|------|-------|
| Branch | `main` |
| Commit | `3d908af` — feat: establish project knowledge and shared evaluation metrics |
| Previous commit | `03ba055` — docs: describe the trained rice detector and remove the old similarity check |
| Remote | `origin https://github.com/muditbillore-prog/CropAI.git` (up to date, commit not yet pushed) |
| Other branch | `3d-view` at `fb76627` (stale, behind main) |
| Working tree | Clean relative to `origin/main`, 23 untracked experiment files remain |
| Last test run | 42 passed, 24 subtests passed (`.venv\Scripts\python.exe -m pytest tests/ -q`) |

## Completed Work

### Phase 1 — This Sprint (Documentation + Evaluation)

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

### Phase 1 Remaining (Owner Approval Required)

| Task | Details |
|------|---------|
| Commit or clean up untracked experiment files | 23 files in working directory not committed (see `docs/PROJECT_KNOWLEDGE.md` for full list and per-file audit) |
| Resolve `3d-view` branch divergence | Branch is stale behind main; uses old similarity check instead of trained detector |
| Push commit `3d908af` to GitHub | Not yet pushed — waiting for owner approval |

### Phase 2 — CropAI Architecture (Planned, Not Started)

| Task | Details |
|------|---------|
| Create `crops/base.py` | `BaseCropClassifier` abstract class |
| Create `config/crop_registry.py` | Crop name → module/config mapping |
| Refactor `app.py` to use crop registry | Replace hardcoded rice model path |
| Move rice-specific code into `crops/rice/` | Modular crop structure |
| Ensure all tests still pass | No behavior change for end users |

### Phase 2 — CropAI Architecture (Planned, Not Started)

| Task | Details |
|------|---------|
| Create `crops/base.py` | `BaseCropClassifier` abstract class |
| Create `config/crop_registry.py` | Crop name → module/config mapping |
| Refactor `app.py` to use crop registry | Replace hardcoded rice model path |
| Move rice-specific code into `crops/rice/` | Modular crop structure |
| Ensure all tests still pass | No behavior change for end users |

## Known Problems

| Problem | Severity | Notes |
|---------|----------|-------|
| Deployed model from overstated split | Medium | `models/best.pt` (99.07% Top-1) is deployed; time-ordered model (83.33% Top-1) is not deployed |
| No independent real-world test set | High | Both evaluations use same-sitting photos; no data from other days, fields, cameras, lighting |
| Five varieties systematically confused | Medium | bhujni→gobind bhog, laisiring→mega dambru, nua dhusri→bhata mali, radha jugal→mega dambru, nua kalajeera→nallu kondam. Cause not established. |
| Rice/not-rice detector on small samples | Medium | 300 dataset + 44 new rice + 94 non-rice photos from few photographers; may block aerial footage |
| Untracked experiment files | Low | 23 files clutter working directory; some duplicate committed functionality |
| `3d-view` branch stale | Low | Behind main on rice detector subsystem |
| README test count outdated | Low | Says 33 tests, actual is 42 |

## Latest Test Results

```
.venv\Scripts\python.exe -m pytest tests/ -q
42 passed, 24 subtests passed in 6.91s
```

Test files:
- `tests/test_maturity.py` — maturity calculation
- `tests/test_model_smoke.py` — trained model (33 classes, probabilities, top-5, deterministic)
- `tests/test_time_split.py` — time-ordered split planner
- `tests/test_low_confidence.py` — low-confidence rule (90% threshold)
- `tests/test_image_loading.py` — image upload handling
- `tests/test_rice_check.py` — rice/not-rice detector math
- `tests/test_evaluation_metrics.py` — per-class precision/recall/F1 (9 tests, new)

## Next Recommended Engineering Task

1. Update `README.md` testing section to reflect 42 tests across 7 test files instead of 33 tests across 6 test files.
2. Present commit plan to owner (7 files: `analyze_test_errors.py`, `evaluation_metrics.py`, `tests/test_evaluation_metrics.py`, `PROJECT_CHARTER.md`, `CHANGELOG.md`, `docs/PROJECT_KNOWLEDGE.md`, `docs/ROADMAP.md`, `AGENTS.md`, `docs/DEVELOPMENT_STATE.md`).
3. After commit approval, proceed to Phase 2 architecture planning.

## Important Constraints

- Do not modify model weights, dataset, or Streamlit interface behavior during Phase 1.
- Do not train new models without owner approval.
- Do not stage or commit the 23 pre-existing untracked experiment files without owner approval.
- Never force-push or reset remote history.