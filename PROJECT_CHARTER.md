# CropAI — Project Charter

## Vision

CropAI is an AI-powered multi-crop agricultural intelligence platform designed to help farmers, agricultural researchers, and institutions identify crops, monitor growth, analyse crop health, and make better agricultural decisions using AI and computer vision.

## Long-Term Ambition

Support multiple major crops, particularly Indian agricultural crops, following a controlled development strategy:

1. **Rice first** — improve and validate the existing rice module.
2. **One crop at a time** — expand to wheat, maize, and other crops sequentially.
3. **Data-gated expansion** — only introduce a crop when suitable datasets and independent testing are available.
4. **Gradual capability growth** — develop crop health, growth monitoring, and field intelligence over time.

## Immediate Priority

Make the existing rice system reliable before expanding to other crops.

## Core Product Modules

| Module | Purpose | Current Status |
|--------|---------|----------------|
| **A — Crop Identification** | Identify crops and varieties where data exists | Rice: implemented (33 varieties). Wheat/maize: not started. |
| **B — Crop Health Intelligence** | Disease, nutrient deficiency, stress detection | Not started. Requires labelled datasets and independent evaluation. |
| **C — Growth and Maturity Intelligence** | Maturity estimation from planting date + duration | Rice: implemented (date-based estimate). Growth-stage detection: not started. |
| **D — Field and Video Intelligence** | Video upload, frame sampling, classification | Rice: implemented (sampled frames). Field-level monitoring: not started. |
| **E — Agricultural Decision Support** | Reports, historical analysis, recommendations | Not started. Recommendations must be grounded in validated information. |

## Target Users

1. **Farmers** — simple interface, understandable results, practical information.
2. **Agricultural researchers and institutions** — detailed analysis, model performance, reports, evaluation information.

## Technical Development Principles

1. Modular architecture.
2. Reusable components.
3. Separate crop-specific models when necessary.
4. Shared dashboard and reporting infrastructure.
5. Testable Python functions.
6. Clear documentation.
7. Reproducible model training and evaluation.
8. Honest model performance reporting.
9. No unnecessary complexity.
10. Maintain compatibility with Windows and Python 3.12.10.

## Dataset and Model Validation Policy

- Check for data leakage before splitting.
- Prefer group-based or time-based splitting when appropriate.
- Keep independent test data separate.
- Report per-class precision, recall, and F1-score.
- Include confusion matrices.
- Report sample counts.
- Identify limitations.
- Never optimise only for accuracy.

The previous random-split result of ~99.07% Top-1 must not be represented as proof of real-world performance. The time-ordered result of ~83.33% Top-1 also needs further validation. Do not replace the deployed model until a replacement has been properly evaluated and approved.

## Development Roadmap (Phases)

1. **Phase 1** — Existing Rice Module Audit and Stabilisation (current).
2. **Phase 2** — CropAI Architecture (modular crop foundation).
3. **Phase 3** — First Additional Crop (wheat investigation).
4. **Phase 4** — Second Additional Crop (maize investigation).
5. **Phase 5** — Crop Health Intelligence.
6. **Phase 6** — Field Intelligence and Decision Support.

These are development phases, not promises that every feature will be completed immediately.

## GitHub Safety Rules

- Never force-push.
- Never reset or overwrite remote history without explicit approval.
- Never delete branches or backups without permission.
- Never upload `.env`, API keys, credentials, or secrets.
- Never upload `.venv`, Python caches, or unnecessary generated files.
- Do not upload raw datasets or large model weights without explicit approval.
- Investigate Git LFS for large assets.
- Never create empty commits just for activity streaks.
- Verify push succeeded before claiming it did.

## Repository

https://github.com/muditbillore-prog/CropAI

---

*This charter is a living document. Update it when project scope, vision, or principles change.*