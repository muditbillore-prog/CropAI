# CropAI — Development Roadmap

Planned development phases and progress. These are development phases, not promises that every feature will be completed immediately.

## Phase 1 — Existing Rice Module Audit and Stabilisation (Current)

**Goal:** Make the existing rice system reliable before expanding to other crops.

### Completed
- Repository history audit (all 31 commits reviewed).
- Current state documented (architecture, model details, implementation status).

### Completed (This Sprint)
- Documentation foundation: `PROJECT_CHARTER.md`, `CHANGELOG.md`, `docs/PROJECT_KNOWLEDGE.md`, `docs/ROADMAP.md`.
- Evaluation improvements: added `evaluation_metrics.py` with shared per-class precision, recall, F1-score, and macro/weighted average computation.
- `analyze_test_errors.py` updated to use shared metric functions from `evaluation_metrics.py`.
- `tests/test_evaluation_metrics.py` added to test the shared metric functions.
- Untracked experiment files audit (23 files reviewed, no deletion without approval).
- Git branch safety review (`main` vs `3d-view`).
- Full test suite execution: 42 tests pass.

### Pending (Phase 1 Remaining)
- Clean up or commit untracked experiment files (pending approval).
- Resolve `3d-view` branch divergence (pending approval).
- Extract shared metric functions into `evaluation_metrics.py` — completed; no remaining Phase 1 evaluation work.

## Phase 2 — CropAI Architecture (Modular Foundation)

**Goal:** Establish a modular crop architecture without rewriting the existing application.

### Planned Tasks
- Create `crops/base.py` — `BaseCropClassifier` abstract class with `load_model()`, `predict()`, `get_classes()`, `get_detector()`, `supports_crop()`.
- Create `config/crop_registry.py` — crop name → module/config mapping.
- Refactor `app.py` to use crop registry instead of hardcoded rice model path.
- Move rice-specific code into `crops/rice/` module.
- Ensure all existing tests still pass after refactor.
- No behavior change for end users (rice works identically).

### Status
📋 Planned — not started.

## Phase 3 — First Additional Crop (Wheat)

**Goal:** Investigate wheat dataset availability and quality.

### Planned Tasks
1. Search for wheat variety datasets (Mendeley Data, Kaggle, ICAR, agricultural research institutes).
2. Assess licensing (CC BY or similar required).
3. Assess image count per class, class balance, quality, environmental diversity, geographic diversity, growth-stage diversity.
4. Check for duplicate and near-duplicate images.
5. Prepare a dataset plan document.
6. Train and evaluate only if sufficient data passes quality checks.
7. Add wheat to crop registry if approved.

### Status
📋 Planned — not started. Blocked by missing dataset verification.

## Phase 4 — Second Additional Crop (Maize)

**Goal:** Investigate maize dataset availability and quality.

### Planned Tasks
Follow the same Phase 3 process for maize.

### Status
📋 Planned — not started. Blocked by missing dataset verification.

## Phase 5 — Crop Health Intelligence

**Goal:** Research and develop a separately validated crop health module.

### Planned Tasks
- Research suitable disease and stress datasets (e.g., PlantVillage).
- Develop plant disease identification, nutrient deficiency indicators, visible stress detection.
- Do not present ordinary image classification as complete crop-health diagnosis.
- Each feature must have suitable labelled datasets and independent evaluation.

### Status
📋 Planned — not started.

## Phase 6 — Field Intelligence and Decision Support

**Goal:** Improve video analysis and develop decision support capabilities.

### Planned Tasks
- Improved video analysis (temporal comparison, better frame sampling).
- Field-level monitoring.
- Drone image integration.
- Crop-specific reports.
- Historical analysis.
- Evidence-based recommendations (grounded in validated information).

### Status
📋 Planned — not started.

## Progress Summary

| Phase | Name | Status |
|-------|------|--------|
| 1 | Existing Rice Module Audit and Stabilisation | 🔄 In progress |
| 2 | CropAI Architecture | 📋 Planned |
| 3 | First Additional Crop (Wheat) | 📋 Planned (blocked by data) |
| 4 | Second Additional Crop (Maize) | 📋 Planned (blocked by data) |
| 5 | Crop Health Intelligence | 📋 Planned |
| 6 | Field Intelligence and Decision Support | 📋 Planned |

---

*Update this document when phases are completed, reprioritised, or new information becomes available.*