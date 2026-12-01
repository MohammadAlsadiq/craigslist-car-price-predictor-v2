# Craigslist Used Car Price Predictor

[![Tests](https://github.com/MohammadAlsadiq/craigslist-car-price-predictor-v2/actions/workflows/tests.yml/badge.svg)](https://github.com/MohammadAlsadiq/craigslist-car-price-predictor-v2/actions/workflows/tests.yml)

**ARTI303 — Programming for Artificial Intelligence | Group Project**

A Python-based machine learning application that estimates the advertised asking price of used vehicles using historical Craigslist listings and vehicle characteristics. The project integrates data preparation, exploratory data analysis, machine learning, and an interactive Streamlit application.

## Project overview

The project aims to provide a practical estimate of a used vehicle's asking price based on its characteristics.

- Validate, clean, and explore the Craigslist used-car dataset.
- Train and evaluate a regression model against a median-price baseline.
- Provide an interactive interface for entering vehicle details and obtaining a predicted price.
- Support reproducibility through shared configuration, automated tests, and documented workflows.

## Methodology

```mermaid
flowchart TD
    A[Raw Craigslist dataset] --> B[Data validation and cleaning]
    B --> C[Exploratory data analysis]
    B --> D[Prepared dataset]
    D --> E[Training and evaluation]
    E --> F[Saved preprocessing and model pipeline]
    F --> G[Streamlit application]
    C --> G
```

The modeling workflow compares a Random Forest regressor with a median-price baseline using MAE, RMSE, and R². Categorical encoding is fitted on the training subset within the model pipeline to reduce data leakage. The application uses the saved model pipeline to generate predictions from user-provided vehicle information.


## Model evaluation

The cleaned dataset contains 209,486 records. A reproducible sample of 100,000 rows was split into 80,000 training and 20,000 test records using a random seed of 42. The Random Forest uses 120 trees.

| Model | MAE (USD) | RMSE (USD) | R² |
| --- | ---: | ---: | ---: |
| Median-price baseline | 9,449.70 | 14,143.36 | -0.0904 |
| Random Forest | 5,624.24 | 9,008.36 | 0.5577 |

Compared with the baseline, the Random Forest reduces MAE by 40.48% and RMSE by 36.31% on the held-out test set. Predictions remain estimates of advertised asking prices, not guaranteed sale prices.

Source: [Saved evaluation metrics](outputs/metrics/metrics.json). The model artifact is generated locally by the training command.


## Technologies

| Technology | Purpose |
| --- | --- |
| Python | Data processing and application development |
| scikit-learn | Preprocessing, regression, and evaluation |
| Streamlit | Interactive user interface |
| joblib | Model persistence |
| pytest | Automated testing |
| GitHub Actions | Continuous integration |
| YAML | Shared project configuration |

## Getting started

Run the following commands from the repository root.

### 1. Clone the repository

```bash
git clone https://github.com/MohammadAlsadiq/craigslist-car-price-predictor-v2.git
cd craigslist-car-price-predictor-v2
```

### 2. Create a virtual environment and install dependencies

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For the remaining commands on Windows, activate the environment using `.\.venv\Scripts\Activate.ps1` or replace `python` with `.\.venv\Scripts\python.exe`.

### 3. Prepare the dataset

Download the Craigslist used-car dataset described in [Dataset Source](docs/DATASET_SOURCE.md). Place the CSV file at:

```text
data/raw/vehicles.csv
```

The raw dataset is not distributed with the repository. Review its license before redistributing it.

### 4. Run the data and training pipelines

```bash
python -m src.data_workflow.pipeline
python -m src.modeling.train
```

The first command prepares the data and generates exploratory analysis outputs. The second trains and evaluates the model and saves the artifacts required for inference. Configuration is managed through [`config.yaml`](config.yaml).

### 5. Launch the application

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, enter the requested vehicle details, and obtain an estimated asking price.

## Testing and quality assurance

Run the automated test suite from the repository root:

```bash
python -m pytest -q
```

The test suite covers data processing, model training, inference, and interface contracts. GitHub Actions provides an automated test workflow.

Latest documented local test run: **33 tests passed** on December 2, 2026 (15.56 seconds).

## Repository structure

```text
.
├── app.py                 # Streamlit entry point
├── config.yaml            # Shared configuration
├── requirements.txt       # Python dependencies
├── src/
│   ├── data_workflow/     # Data processing and exploration
│   ├── modeling/          # Training and inference
│   ├── interface/         # Application interface
│   └── shared/            # Shared configuration and utilities
├── data/                  # Raw and processed data (local as applicable)
├── outputs/               # Generated artifacts and evaluation outputs
├── tests/                 # Automated tests
├── docs/                  # Project and technical documentation
├── ai_usage/              # AI assistance records
├── reports/               # Report sections and final deliverables
├── slides/                # Presentation sections and final deliverables
├── plan/                  # Project coordination plan
└── .github/               # Ownership and CI configuration
```

## Project documentation

- [Dataset source](docs/DATASET_SOURCE.md)
- [Ownership and integration contracts](docs/OWNERSHIP_AND_CONTRACTS.md)
- [Rubric and evidence matrix](docs/RUBRIC_MATRIX.md)
- [AI usage policy](docs/AI_USAGE_POLICY.md)
- [Report deliverables](reports/final/)
- [Presentation deliverables](slides/final/)

## Limitations

- The dataset contains advertised asking prices, not confirmed transaction prices.
- Missing values, duplicate listings, regional differences, and historical market conditions may affect prediction accuracy.
- The configurable row limit can restrict the amount of data used during training.
- Predictions are estimates and should not be treated as professional vehicle valuations.
- Only load trusted serialized model artifacts.

## Team

This project was developed collaboratively by a four-member Computer Science team for ARTI303. Responsibilities include data engineering, machine learning, application development, integration, quality assurance, and technical documentation.

Internal ownership and review responsibilities are maintained in the [ownership documentation](docs/OWNERSHIP_AND_CONTRACTS.md).
