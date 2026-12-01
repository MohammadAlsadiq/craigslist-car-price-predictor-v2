"""Data preparation and data-quality assurance checks for M1."""
from pathlib import Path

import pandas as pd
import pytest

from src.data_workflow.pipeline import clean, load, validate

CFG = {
    "features": {
        "numeric": ["year", "odometer"],
        "categorical": ["manufacturer", "fuel", "transmission"],
        "target": "price",
    },
    "cleaning": {
        "min_price": 500,
        "max_price": 150000,
        "min_year": 1980,
        "max_year": 2027,
        "max_odometer": 500000,
    },
}


def make_rows(**overrides):
    """Return one valid row, with optional column values overridden."""
    row = {
        "year": 2018,
        "odometer": 45000,
        "manufacturer": "Toyota",
        "fuel": "gas",
        "transmission": "automatic",
        "price": 12000,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_missing_columns():
    with pytest.raises(ValueError, match="missing columns"):
        validate(pd.DataFrame({"price": [1000]}), CFG)


def test_empty_dataframe_is_rejected():
    columns = ["year", "odometer", "manufacturer", "fuel", "transmission", "price"]
    with pytest.raises(ValueError, match=r"empty=True"):
        validate(pd.DataFrame(columns=columns), CFG)


def test_empty_csv_file_is_reported(tmp_path: Path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Could not load"):
        load(empty_csv)


def test_invalid_prices_are_removed():
    data = pd.concat(
        [make_rows(price=12000), make_rows(price=0), make_rows(price=-5), make_rows(price=200000)],
        ignore_index=True,
    )
    result = clean(validate(data, CFG), CFG)
    assert result["price"].tolist() == [12000]


def test_invalid_years_are_removed():
    data = pd.concat(
        [make_rows(year=2018), make_rows(year=1979), make_rows(year=2028)],
        ignore_index=True,
    )
    result = clean(validate(data, CFG), CFG)
    assert result["year"].tolist() == [2018]


def test_invalid_mileage_is_removed():
    data = pd.concat(
        [make_rows(odometer=45000), make_rows(odometer=-1), make_rows(odometer=500001)],
        ignore_index=True,
    )
    result = clean(validate(data, CFG), CFG)
    assert result["odometer"].tolist() == [45000]


def test_non_numeric_price_year_and_mileage_are_removed():
    data = pd.concat(
        [
            make_rows(),
            make_rows(price="not-a-price"),
            make_rows(year="unknown"),
            make_rows(odometer="unknown"),
        ],
        ignore_index=True,
    )
    result = clean(validate(data, CFG), CFG)
    assert len(result) == 1
    assert result.iloc[0]["price"] == 12000


def test_duplicate_rows_are_removed():
    valid = make_rows()
    data = pd.concat([valid, valid, make_rows(price=13000)], ignore_index=True)
    result = clean(validate(data, CFG), CFG)
    assert len(result) == 2
    assert result["price"].tolist() == [12000, 13000]


def test_missing_categorical_values_become_unknown():
    data = make_rows(manufacturer=None, fuel="", transmission=" AUTOMATIC ")
    result = clean(validate(data, CFG), CFG)
    assert result.iloc[0]["manufacturer"] == "unknown"
    assert result.iloc[0]["fuel"] == "unknown"
    assert result.iloc[0]["transmission"] == "automatic"


def test_clean_filters_invalid_prices():
    data = pd.concat([make_rows(price=10000), make_rows(price=-5)], ignore_index=True)
    assert len(clean(validate(data, CFG), CFG)) == 1