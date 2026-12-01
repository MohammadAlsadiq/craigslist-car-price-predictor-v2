# Instructor grading crosswalk (15 marks)

Based on the existing rubric crosswalk and the repository audit on December 2, 2026. This matrix records available evidence, not marks awarded or unverified completion. The course guidelines are in [docs/reference](reference/ARTI303_Final_Project_Guidelines.pdf).

| Criterion | Marks | Evidence and verification status |
|---|---:|---|
| Problem definition & proposed solution | 2 | [README](../README.md): problem, objectives and proposed prediction workflow. Final report introduction and target-user coverage require final review. |
| Data processing & exploration | 3 | [Data workflow](../src/data_workflow/), [data summary](../outputs/reports/data_summary.json), [raw price distribution](../outputs/figures/raw_price_distribution.png), [dataset source](DATASET_SOURCE.md). Data tests included in the passing suite; final chart path and dataset licensing require verification. |
| Python programming & code quality | 3 | [Source modules](../src/), [configuration](../config.yaml), [shared utilities](../src/shared/), [tests](../tests/). Local execution: 33 tests passed in 15.56 seconds. Remote CI and a clean-environment setup remain to be verified. |
| AI implementation & evaluation | 3 | [Modeling code](../src/modeling/), [saved metrics](../outputs/metrics/metrics.json), [held-out predictions](../outputs/reports/heldout_predictions.csv). Random Forest MAE 5,624.24 USD, RMSE 9,008.36 USD, R² 0.5577; median baseline comparison recorded. Independent reproduction of these metrics was not part of this audit. |
| Streamlit application | 2 | [App entry point](../app.py), [interface](../src/interface/), [interface tests](../tests/interface/). Interactive launch, prediction, invalid input behavior and chart display require manual verification. |
| Report, reproducibility, AI usage & presentation | 2 | [Setup instructions](../README.md), [AI usage logs](../ai_usage/), [report folder](../reports/final/), [presentation folder](../slides/final/). Final files, report headings, figure references, slide contents and all member AI logs require final review. |
| **Total available** | **15** | No instructor score claimed. |

## Remaining submission checks

- [ ] Verify topic registration and instructor approval against the official record.
- [ ] Verify dataset URL, usage/license and absence of confidential records.
- [ ] Confirm member identities, branch contributions and ownership review.
- [ ] Run the application and verify a valid prediction and an invalid-input case.
- [ ] Review report headings, citations, figures and reported metrics against source artifacts.
- [ ] Review each member's AI usage log and corrections.
- [ ] Add approved final report and presentation files.
- [ ] Verify remote CI and reproducible setup from the repository root.
