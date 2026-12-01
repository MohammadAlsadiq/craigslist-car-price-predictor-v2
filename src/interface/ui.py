
"""M3-owned Streamlit UI for used-car price prediction."""

import logging
from pathlib import Path

import streamlit as st

from src.shared.config import load_config, setup_logging
from src.modeling.inference import validate_car, predict_price

LOG = logging.getLogger(__name__)

# Repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(path_value):
    """Resolve a configured path relative to the repository root."""
    path = Path(path_value)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def resolve_chart_path(chart_value):
    """Find the EDA chart, including the existing double PNG extension."""
    chart_path = project_path(chart_value)

    candidates = [
        chart_path,
        chart_path.with_name(chart_path.name + ".png"),
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return chart_path


def main():
    """Render the car form, prediction and EDA chart."""

    setup_logging()

    st.set_page_config(
        page_title="Used Car Price Predictor",
        layout="wide"
    )

    st.title("Craigslist Used Car Price Predictor")

    st.caption(
        "Illustrative estimate of a listing price in USD, "
        "not a confirmed sale price."
    )

    # Load project configuration
    try:
        cfg = load_config(PROJECT_ROOT / "config.yaml")

        model_path = project_path(cfg["paths"]["model"])
        chart_path = resolve_chart_path(cfg["paths"]["chart"])

    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()

    # Car information form
    st.subheader("Enter car specifications")

    with st.form("car_specs"):

        left, right = st.columns(2)

        with left:

            manufacturer = st.text_input(
                "Manufacturer",
                value="toyota"
            )

            year = st.number_input(
                "Model year",
                min_value=int(cfg["cleaning"]["min_year"]),
                max_value=int(cfg["cleaning"]["max_year"]),
                value=2018,
                step=1
            )

            odometer = st.number_input(
                "Odometer (miles)",
                min_value=0,
                max_value=int(cfg["cleaning"]["max_odometer"]),
                value=65000,
                step=1000
            )

        with right:

            fuel = st.selectbox(
                "Fuel",
                ["gas", "diesel", "hybrid", "electric", "other"]
            )

            transmission = st.selectbox(
                "Transmission",
                ["automatic", "manual", "other"]
            )

        submitted = st.form_submit_button(
            "Predict price",
            use_container_width=True
        )

    # Prediction
    if submitted:

        try:
            car = validate_car(
                int(year),
                float(odometer),
                manufacturer,
                fuel,
                transmission,
                cfg
            )

            amount = predict_price(
                model_path,
                car
            )

            st.success("Prediction completed successfully.")

            st.metric(
                "Estimated listing price (USD)",
                f"${amount:,.0f}"
            )

        except FileNotFoundError:
            st.warning(
                "The trained M2 model is not available yet. "
                f"Expected location: {model_path}. "
                "Prediction will work after the trained model is added."
            )

        except ValueError as exc:
            st.warning(str(exc))

        except Exception:
            LOG.exception("Unexpected prediction error")

            st.error(
                "Prediction failed. See application logs for details."
            )

    # EDA visualization from M1
    st.divider()

    st.subheader("Exploratory Data Analysis")

    if chart_path.is_file():

        st.image(
            str(chart_path),
            caption="Distribution of cleaned Craigslist listing prices"
        )

        st.success("M1 EDA chart loaded successfully.")

    else:

        st.info(
            "EDA chart is not available yet. "
            f"Expected location: {chart_path}"
        )


if __name__ == "__main__":
    main()
