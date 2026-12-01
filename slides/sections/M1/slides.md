# M1: Data QA and explain transformations

## Slide 1 – Dataset and M1 responsibility
- Source dataset reported: 426,880 rows and 26 columns.
- M1 handoff: `year`, `odometer`, `manufacturer`, `fuel`, `transmission`, `price`.
- Price is an asking/listing price (USD); odometer is in miles, subject to metadata confirmation.

## Slide 2 – Cleaning transformations
- Convert year, odometer, and price to numeric values.
- Normalize categorical values: trim, lowercase, fill missing/blank values as `unknown`.
- Drop rows missing numeric features or target.
- Remove exact duplicate rows.
- Apply configured bounds: price USD 500–150,000; year 1980–2027; odometer 0–500,000 miles.

## Slide 3 – Data QA evidence
- Tests cover missing columns, empty DataFrame/CSV, invalid price, invalid year, invalid mileage, duplicate handling, and categorical normalization.
- Verified: `pytest -q tests/data` → 10 passed; `pytest -q` → 33 passed.
- M2 leakage check: `test_post_split_fitting_prevents_leakage` → 1 passed.

## Slide 4 – EDA and handoff
- Cleaned rows: 209,486 from 426,880 reported source rows.
- Median price: USD 11,499; mean price: USD 15,509.89.
- Distinct manufacturers: 43.
- Price histogram: `outputs/figures/price_distribution.png`; x-axis labelled Listing price (USD).
- M2 trains preprocessing/OneHotEncoder after train/test split; M2 confirmation of unchanged six-column contract is still required.

> Final integration by M4. Replace any provisional figures with the latest verified outputs before submission.
