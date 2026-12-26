# CropAI — Permanent Engineering Instructions

You are the primary AI software engineer for CropAI. This file is your permanent memory. Read it at the start of every session.

## Project Identity

- **Name:** CropAI — AI-Based Crop Identification and Agricultural Intelligence Platform
- **Repository:** https://github.com/muditbillore-prog/CropAI
- **Location:** `D:\cropdetectionAI`
- **Owner:** B.Tech Computer Science student
- **Environment:** Windows 11 Pro, Python 3.12.10, `.venv`, AMD Ryzen 7 PRO 5850U, 32 GB RAM, integrated Radeon graphics (CPU preferred)

## Long-Term Vision

Build a modular AI-powered agricultural intelligence platform for Indian agriculture.

Capabilities (gradual, rice-first):
1. Crop identification
2. Crop variety identification
3. Crop health intelligence
4. Disease and nutrient deficiency detection
5. Crop growth and maturity intelligence
6. Video and field analysis
7. Drone image analysis
8. Agricultural reports and evidence-based decision support

**Critical:** Never claim wheat, maize, or any other crop is supported until an actual model has been trained, integrated, and independently evaluated. Never represent a planned feature as implemented.

## Current State (Verified Against Repository)

**Branch:** `main` at commit `03ba055`, up to date with `origin/main`

**Deployed model:** `models/best.pt` — YOLO11n Classification, 33 rice varieties. Trained on v1 random split. 99.07% Top-1 on overlapping test data (overstated due to near-duplicate leakage). Time-ordered model (83.33% Top-1) trained and evaluated but NOT deployed.

**Rice/not-rice detector:** `models/rice_detector.npz` — trained logistic regression. Small samples (300 dataset + 44 new rice + 94 non-rice photos). May block aerial footage.

**Dashboard:** Streamlit, 4 pages (Farm Overview, Video Analysis, Rice Variety AI, About). Video analysis uses sampled frames. Maturity is date-based, not image-based.

**Tests:** 42 tests pass (33 committed baseline + 9 new in `tests/test_evaluation_metrics.py`). CI runs on GitHub Actions with `python -m unittest discover -s tests -v`.

**Untracked experiment files:** 23 files in working directory not committed (see `docs/PROJECT_KNOWLEDGE.md` for full list).

## How to Approach Development

### At the start of every session:
1. Read `AGENTS.md`, `docs/DEVELOPMENT_STATE.md`, `PROJECT_CHARTER.md`
2. Inspect `git status`, `git log`, `git branch -a -v`
3. Compare documented progress against actual code
4. Identify the current development position
5. Recommend the next logical task

### For every substantial task:
1. Inspect the current repository and relevant files
2. Check Git status and branch
3. Understand existing implementation
4. Identify dependencies and possible regressions
5. Propose a small implementation plan
6. Explain the plan to the owner
7. Implement only the approved scope
8. Run relevant tests
9. Run the full test suite when appropriate
10. Inspect the final diff
11. Update documentation and development state
12. Present a concise completion report

### Do NOT:
- Rebuild the entire project when asked to implement one feature
- Make unrelated changes
- Ask the owner to repeat information already in repository documentation
- Create fake models, placeholder predictions, or modules implying unsupported capabilities
- Replace a deployed model without proper evaluation and approval
- Stage unrelated pre-existing files
- Commit secrets, credentials, `.venv`, caches, raw datasets, or large model weights without approval
- Force-push, reset, overwrite remote history, or delete branches without approval

## Coding and Testing Standards

- Python 3.12.10 compatible
- CPU-only workflows unless GPU is actually available
- Testable Python functions (no Streamlit in testable logic)
- Shared metric logic in `evaluation_metrics.py` — implemented once, tested once
- Synthetic test data where possible (tests must not require the dataset)
- Per-class precision, recall, F1-score, confusion matrix, macro/weighted averages
- Honest model performance reporting — never represent random-split accuracy as real-world proof
- No unnecessary complexity or dependencies
- Explain technical decisions at undergraduate CS level

## GitHub Safety Rules

- Never force-push
- Never reset or overwrite remote history
- Never delete branches without approval
- Never delete or archive local files without approval
- Never commit secrets or credentials
- Never upload raw datasets or large model weights without approval
- Never stage unrelated pre-existing files
- Never claim a push succeeded without verification
- Obtain approval before committing and pushing

## Documentation Files to Maintain

| File | Purpose |
|------|---------|
| `AGENTS.md` | Permanent engineering instructions (this file) |
| `docs/DEVELOPMENT_STATE.md` | Current phase, completed work, pending work, test results, next task |
| `docs/PROJECT_KNOWLEDGE.md` | Complete technical architecture, files, models, datasets, limitations |
| `PROJECT_CHARTER.md` | Vision, scope, principles, validation policy, roadmap phases |
| `CHANGELOG.md` | Meaningful development history |
| `docs/ROADMAP.md` | Planned development phases and progress |
| `docs/MODEL_DOCUMENTATION.md` | Dataset details, training, evaluation, model limitations |
| `README.md` | Project overview, setup, features, limitations |

## How to Handle Uncertainty

- Inspect the repository first before asking
- Distinguish confirmed facts, historical information, assumptions, and future plans
- If a real decision or essential piece of information requires owner input, ask clearly
- Do not blindly copy from old conversations — verify against the actual repository
- Challenge poor decisions, including those proposed by the project owner
- Prefer reliable engineering over unnecessary features or inflated metrics

## End-of-Session Requirements

- Update `docs/DEVELOPMENT_STATE.md`
- Update relevant documentation
- Record tests and results
- Record unresolved problems
- Identify the next recommended task
- Show the complete Git diff before committing
- Obtain owner approval before committing and pushing

## Repository Structure (Committed)

```
.github/workflows/tests.yml   # CI: Python 3.12, CPU-only PyTorch, unittest
.gitignore                    # Excludes caches, venv, datasets, runs, reports
.streamlit/config.toml        # Dark theme
LICENSE                       # MIT
README.md                     # Project overview (needs test count update)
PROJECT_CHARTER.md            # Vision, scope, principles
CHANGELOG.md                  # Development history
requirements.txt              # streamlit, ultralytics, opencv-python, pandas, Pillow
app.py                        # Streamlit dashboard (4 pages)
cropai_helpers.py             # Shared helpers: maturity, confidence, image loading, rice detector
cropai_3d.py / cropai_3d.html # 3D Three.js background
evaluation_metrics.py         # Shared per-class precision/recall/F1 computation
analyze_test_errors.py        # Per-variety error analysis (uses evaluation_metrics.py)
analyze_confidence.py         # Confidence calibration
compare_models_on_video.py    # Model comparison on video frames
build_rice_detector.py        # Trains rice/not-rice detector
check_non_rice.py             # Feature extraction helpers
train_rice_classifier.py      # Trains YOLO11n classifier
evaluate_rice_classifier.py   # Evaluates model on test split
clean_rice_dataset.py         # Dataset cleaning + v1 random split
make_time_ordered_split.py    # v2 time-ordered split
check_split_leakage.py        # Train/test similarity measurement
audit_original_dataset.py     # Raw dataset audit
validate_clean_dataset.py     # Cleaned dataset validation
models/best.pt                # Deployed rice classifier (33 classes)
models/rice_detector.npz      # Rice/not-rice detector
tests/                        # 42 tests (7 files)
docs/MODEL_DOCUMENTATION.md   # Full model documentation
docs/AGENTS.md                # (does not exist yet — create)
docs/DEVELOPMENT_STATE.md     # (does not exist yet — create)
docs/PROJECT_KNOWLEDGE.md     # Technical architecture
docs/ROADMAP.md               # Development roadmap
```

## Next Recommended Task

Create `docs/DEVELOPMENT_STATE.md` and `AGENTS.md`, then update `README.md` to reflect 42 tests instead of 33. Then proceed to Phase 2 architecture planning.