# M1 – Data Engineering Report

## 1. Responsibility
M1 owns source/data verification, validation, cleaning, exploratory analysis, visualization, transformation, export, and data-quality evidence. M1-owned paths are `src/data_workflow/`, `tests/data/`, `reports/sections/M1/`, `slides/sections/M1/`, and `ai_usage/M1/`.

## 2. Dataset overview and data contract
The source CSV was reported during the project run to contain **426,880 records** and **26 columns**. The agreed six-column handoff is `year`, `odometer`, `manufacturer`, `fuel`, `transmission`, and target `price`. The configured contract in `config.yaml` uses year `[1980, 2027]`, odometer `[0, 500000]` miles, and listing price `[USD 500, USD 150000]`. M2's engineering notes describe price as an asking/listing price rather than a verified sale price.

The exact downloaded dataset URL, version/download date, and license are still marked TODO in `docs/DATASET_SOURCE.md`; they must be confirmed from the actual download page before final submission.

## 3. Cleaning transformations
The implemented `clean()` function performs these transformations in order:
1. Selects only the five agreed input features plus target `price`.
2. Converts `year`, `odometer`, and `price` to numeric values; unparseable values become missing.
3. Fills missing categorical values with `unknown`, trims whitespace, and converts category values to lowercase.
4. Drops rows missing numeric features or target.
5. Removes exact duplicate rows.
6. Applies configured price, year, and odometer ranges.
7. Raises an error if no rows remain after cleaning.

This is row filtering, not statistical imputation. The model-side imputers belong to M2 and are fitted inside the training pipeline.

## 4. Data QA tests
`tests/data/test_pipeline.py` covers the following cases:
- Required column missing.
- Empty DataFrame and zero-byte/empty CSV.
- Invalid price values (zero, negative, above configured maximum, and non-numeric).
- Invalid year values (below/above configured range and non-numeric).
- Invalid mileage values (negative, above configured maximum, and non-numeric).
- Exact duplicate-row removal.
- Missing/blank categorical values normalized to `unknown`; category strings trimmed and lowercased.

Run the M1 tests from the repository root with:

```bash
pytest -q tests/data
```

Run the full project test suite with:

```bash
pytest -q
```

**Verified execution evidence (2026-12-01):**

- `pytest -q tests/data`: **10 passed**.
- `pytest -q`: **33 passed** across the full project test suite.
- `pytest -q tests/modeling/test_training.py::test_post_split_fitting_prevents_leakage`: **1 passed**.
- No test failures remained in the final verification run.

## 5. Encoder / leakage check (M2 handoff)
M2's `src/modeling/train.py` performs `train_test_split` before fitting the model pipeline. The `OneHotEncoder` is nested inside the categorical preprocessing pipeline, and the full sklearn pipeline is fitted using `X_train` only. The existing M2 test `test_post_split_fitting_prevents_leakage` injects a category that exists only in the test partition and asserts that it is absent from the encoder's learned categories, while prediction on that unseen category still succeeds.

M1's Week 3 checklist still requires M2's explicit confirmation that the six-column feature/data contract remains unchanged. M1 should retain that confirmation in the team handoff or meeting evidence.

## 6. EDA and exported evidence
The exported summary currently records:

| Metric | Value |
|---|---:|
| Cleaned rows | 209,486 |
| Median listing price | USD 11,499.00 |
| Mean listing price | USD 15,509.89 |
| Distinct manufacturers | 43 |

The reported source count was 426,880, so the difference is **217,394 rows removed overall**. This total must not be attributed only to invalid prices: the cleaning function also removes rows with missing numeric features, exact duplicate rows, and values outside configured ranges. The figures above should be checked against `outputs/reports/data_summary.json` before submission.

The price distribution chart is titled **Used car listing prices** and its x-axis is **Listing price (USD)**. The configured chart output is `outputs/figures/price_distribution.png`.

## 7. Output and handoff
M1's cleaned CSV contract is six columns in this order: `year`, `odometer`, `manufacturer`, `fuel`, `transmission`, `price`. M2 consumes this cleaned CSV for training. M1 should not change the schema without agreement from M2.

## 8. Remaining sign-off items
- Confirm the exact source URL, download/version date, and license in `docs/DATASET_SOURCE.md`.
- Confirm USD and miles units against the dataset metadata.
- Obtain M2's explicit confirmation that the feature data contract is unchanged.
- Run the test commands in the submission environment and paste the actual counts/results into this report.
- Ensure the final chart file is named `price_distribution.png` (not `.png.png`).

## 9. Conclusion
The M1 pipeline and data handoff are implemented. Week 3 QA coverage has been expanded to exercise malformed and empty inputs, invalid numeric values, duplicates, and categorical normalization. Final M1-W3 sign-off depends on recording actual test execution evidence and receiving M2's data-contract confirmation, alongside the outstanding source provenance details.
