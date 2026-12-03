# M3 AI usage evidence

Record actual prompts or accurate summaries, independent checks, corrections and what was ultimately implemented.

| Date | Tool | Prompt (summary) | Suggested content | Independent checks/corrections | Implemented by student |
|---|---|---|---|---|---|
| 2026-12-01 | ChatGPT | Help integrate the M3 Streamlit interface with M1's EDA chart and M2's trained model. | Improve project-root path resolution, configuration loading, chart path handling and user-facing error messages when the model is unavailable. | Student inspected the configuration and M2 training code, ran the application and confirmed the EDA chart was displayed. All 25 tests passed. | Updated `src/interface/ui.py`, committed the changes in `cfe9083`, and merged PR #4 into `main`. |
| 2026-12-02 | ChatGPT | Investigate the missing M2 model artifact and identify what is needed to complete M3 prediction integration. | Inspect M2's training and inference modules and identify the expected model artifact and integration dependency. | Student inspected `origin/feature/m2-model`, `train.py` and `inference.py`. The `outputs/models` directory contained only `.gitkeep`; the training code uses `joblib.dump` to save the model. | M3 UI handles the missing model with a clear warning. Real prediction validation remains pending the M2 model artifact. |
| 2026-12-03 | ChatGPT | Prepare the M3 AI usage evidence log using the actual project conversation and implementation history. | Draft an evidence log following the existing M4 format. | Student should verify dates, Git history, test results and implementation details before submission. | Reviewed and saved by student; final submission review pending. |

