"""Streamlit UI for Bengaluru House Price Prediction."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.preprocessing import (
    normalize_whitespace,
    parse_availability_status,
    parse_bhk,
    parse_total_sqft,
    prepare_inference_frame,
)

ROOT = pathlib.Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
CLEANED_DATA_PATH = ARTIFACTS_DIR / "cleaned_data.csv"
LOCATION_STATS_PATH = ARTIFACTS_DIR / "location_stats.csv"
DIAGNOSTICS_PATH = ARTIFACTS_DIR / "test_diagnostics.csv"

st.set_page_config(
    page_title="Bengaluru Home Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.14), rgba(13, 148, 136, 0.12));
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1rem;
    }
    .hero-label {
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.8;
        margin-bottom: 0.3rem;
    }
    .hero-price {
        font-size: 2.6rem;
        font-weight: 800;
        line-height: 1.1;
        margin-bottom: 0.35rem;
    }
    .hero-sub {
        font-size: 0.98rem;
        opacity: 0.88;
    }
    .stat-card {
        border: 1px solid rgba(148, 163, 184, 0.30);
        background: rgba(148, 163, 184, 0.06);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        height: 100%;
    }
    .stat-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.72;
        margin-bottom: 0.25rem;
    }
    .stat-value {
        font-size: 1.25rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .stat-delta {
        font-size: 0.8rem;
        opacity: 0.78;
        margin-top: 0.2rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def format_inr_lakhs(lakhs: float) -> str:
    """Format price given in Lakhs into a crisp INR string."""
    if lakhs >= 100.0:
        return f"₹{lakhs / 100.0:.2f} Cr"
    return f"₹{lakhs:.2f} L"


def format_inr_full(lakhs: float) -> str:
    """Format Lakhs as both Lakhs and Crores when helpful."""
    if lakhs >= 100.0:
        return f"₹{lakhs / 100.0:.2f} Cr ({lakhs:.1f} L)"
    return f"₹{lakhs:.2f} Lakhs"


def render_stat_card(label: str, value: str, delta: str = "") -> None:
    delta_html = f'<div class="stat-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model() -> Any:
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata() -> dict[str, Any]:
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_cleaned_data() -> pd.DataFrame:
    return pd.read_csv(CLEANED_DATA_PATH)


@st.cache_data
def load_location_stats() -> pd.DataFrame:
    return pd.read_csv(LOCATION_STATS_PATH)


@st.cache_data
def load_diagnostics() -> pd.DataFrame:
    return pd.read_csv(DIAGNOSTICS_PATH)


def predict_price(
    model: Any,
    metadata: dict[str, Any],
    location: str,
    area_type: str,
    availability_status: str,
    total_sqft: float,
    bhk: int,
    bath: int,
    balcony: int,
) -> tuple[float, float, float, float]:
    """Return (pred_lakhs, low_lakhs, high_lakhs, ppsf)."""
    valid_locs = set(metadata["locations"])
    features = prepare_inference_frame(
        location=location,
        area_type=area_type,
        availability_status=availability_status,
        total_sqft=total_sqft,
        bhk=bhk,
        bath=bath,
        balcony=balcony,
        valid_locations=valid_locs,
    )
    pred = float(np.clip(model.predict(features)[0], a_min=5.0, a_max=None))
    interval = metadata["prediction_interval"]
    low = pred * float(interval["low_multiplier"])
    high = pred * float(interval["high_multiplier"])
    ppsf = (pred * 100000.0) / max(float(total_sqft), 1.0)
    return pred, low, high, ppsf


def get_comparables(
    df: pd.DataFrame,
    location: str,
    bhk: int,
    total_sqft: float,
    limit: int = 6,
) -> pd.DataFrame:
    loc_df = df[df["location"] == location].copy()
    if len(loc_df) < limit:
        loc_df = df[df["bhk"] == bhk].copy()
    loc_df["similarity_score"] = (
        (loc_df["bhk"] - bhk).abs() * 350.0 + (loc_df["total_sqft"] - total_sqft).abs()
    )
    cols = [
        "location",
        "area_type",
        "availability_status",
        "bhk",
        "bath",
        "balcony",
        "total_sqft",
        "price",
        "price_per_sqft",
    ]
    return loc_df.sort_values("similarity_score").head(limit)[cols].reset_index(drop=True)


def check_artifacts() -> bool:
    return all(
        p.exists()
        for p in (
            MODEL_PATH,
            METADATA_PATH,
            CLEANED_DATA_PATH,
            LOCATION_STATS_PATH,
            DIAGNOSTICS_PATH,
        )
    )


def apply_preset(preset: dict[str, Any]) -> None:
    for key, val in preset.items():
        st.session_state[key] = val


def main() -> None:
    if not check_artifacts():
        st.error("Model artifacts are missing. Run `python train_model.py` first to train and save the model.")
        st.stop()

    model = load_model()
    metadata = load_metadata()
    cleaned_df = load_cleaned_data()
    location_stats = load_location_stats()
    diagnostics_df = load_diagnostics()

    locations: list[str] = metadata["locations"]
    area_types: list[str] = metadata["area_types"]
    statuses: list[str] = metadata["availability_statuses"]
    best_row = next(
        (r for r in metadata["model_comparison"] if r["model"] == metadata["best_model"]),
        metadata["model_comparison"][0],
    )

    # Initialize session defaults once
    default_loc = "Whitefield" if "Whitefield" in locations else locations[0]
    default_area = "Super built-up Area" if "Super built-up Area" in area_types else area_types[0]
    default_status = "Ready To Move" if "Ready To Move" in statuses else statuses[0]

    defaults = {
        "inp_location": default_loc,
        "inp_area_type": default_area,
        "inp_status": default_status,
        "inp_sqft": 1250,
        "inp_bhk": 2,
        "inp_bath": 2,
        "inp_balcony": 1,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Sidebar
    with st.sidebar:
        st.markdown("## 🏠 NammaHome Valuator")
        st.caption("Bengaluru residential property price predictor powered by scikit-learn & Streamlit.")
        st.divider()

        st.markdown("#### Quick Presets")
        presets = [
            (
                "Whitefield · 2 BHK",
                {
                    "inp_location": "Whitefield",
                    "inp_area_type": "Super built-up Area",
                    "inp_status": "Ready To Move",
                    "inp_sqft": 1200,
                    "inp_bhk": 2,
                    "inp_bath": 2,
                    "inp_balcony": 1,
                },
            ),
            (
                "Indira Nagar · 3 BHK",
                {
                    "inp_location": "Indira Nagar",
                    "inp_area_type": "Built-up Area",
                    "inp_status": "Ready To Move",
                    "inp_sqft": 1850,
                    "inp_bhk": 3,
                    "inp_bath": 3,
                    "inp_balcony": 2,
                },
            ),
            (
                "Electronic City · 2 BHK",
                {
                    "inp_location": "Electronic City",
                    "inp_area_type": "Super built-up Area",
                    "inp_status": "Under Construction",
                    "inp_sqft": 1050,
                    "inp_bhk": 2,
                    "inp_bath": 2,
                    "inp_balcony": 1,
                },
            ),
            (
                "Rajaji Nagar · 4 BHK",
                {
                    "inp_location": "Rajaji Nagar",
                    "inp_area_type": "Super built-up Area",
                    "inp_status": "Ready To Move",
                    "inp_sqft": 3100,
                    "inp_bhk": 4,
                    "inp_bath": 4,
                    "inp_balcony": 2,
                },
            ),
        ]
        for label, cfg in presets:
            if cfg["inp_location"] in locations and cfg["inp_area_type"] in area_types:
                st.button(
                    label,
                    key=f"preset_{label}",
                    on_click=apply_preset,
                    args=(cfg,),
                    width="stretch",
                )

        st.divider()
        st.markdown("#### Active Model")
        st.markdown(f"**{metadata['best_model']}**")
        c1, c2 = st.columns(2)
        c1.metric("Holdout R²", f"{best_row['test_r2']:.3f}")
        c2.metric("MAE", f"₹{best_row['test_mae_lakhs']:.1f}L")
        c3, c4 = st.columns(2)
        c3.metric("RMSE", f"₹{best_row['test_rmse_lakhs']:.1f}L")
        c4.metric("MAPE", f"{best_row['test_mape_pct']:.1f}%")
        st.caption(
            f"Trained on **{metadata['cleaned_rows']:,}** cleaned records "
            f"(from {metadata['raw_rows']:,} raw rows) across **{len(locations)}** locations."
        )

    # Header
    st.title("Bengaluru House Price Predictor")
    st.caption(
        "Estimate property values across Bengaluru neighborhoods, explore market trends, "
        "inspect model accuracy, or batch-score your own CSV."
    )

    tab_predict, tab_explore, tab_model, tab_batch = st.tabs(
        ["🔮 Price Estimator", "📊 Market Explorer", "🧠 Model & Pipeline", "📂 Batch Predict"]
    )

    # ------------------------------------------------------------------ #
    # TAB 1: PRICE ESTIMATOR
    # ------------------------------------------------------------------ #
    with tab_predict:
        col_form, col_result = st.columns([1.0, 1.35], gap="large")

        with col_form:
            st.subheader("Property Details")
            selected_location = st.selectbox(
                "Location / Neighborhood",
                options=locations,
                key="inp_location",
                help="Locations with fewer than 11 listings in the training data are grouped into 'Other'.",
            )
            selected_area_type = st.selectbox(
                "Area Type",
                options=area_types,
                key="inp_area_type",
            )
            selected_status = st.radio(
                "Possession Status",
                options=statuses,
                horizontal=True,
                key="inp_status",
            )
            total_sqft = st.number_input(
                "Total Area (sq. ft.)",
                min_value=300,
                max_value=20000,
                step=25,
                key="inp_sqft",
            )
            r1, r2, r3 = st.columns(3)
            with r1:
                bhk = st.number_input("BHK / Bedrooms", min_value=1, max_value=10, step=1, key="inp_bhk")
            with r2:
                bath = st.number_input("Bathrooms", min_value=1, max_value=12, step=1, key="inp_bath")
            with r3:
                balcony = st.number_input("Balconies", min_value=0, max_value=6, step=1, key="inp_balcony")

            # Friendly domain validation warnings
            sqft_per_bhk = total_sqft / max(bhk, 1)
            if sqft_per_bhk < 300:
                st.warning(
                    f"Heads up: {sqft_per_bhk:.0f} sq. ft. per BHK is unusually compact "
                    "(training data starts at 300 sq. ft./BHK)."
                )
            elif sqft_per_bhk > 2000:
                st.info(
                    f"Note: {sqft_per_bhk:.0f} sq. ft. per BHK is luxury-sized "
                    "(outside the typical 300–2,000 sq. ft./BHK training range)."
                )
            if bath > bhk + 2:
                st.warning("Bathrooms exceed BHK + 2, which is outside typical residential training records.")

            # Run live prediction
            pred, low, high, ppsf = predict_price(
                model=model,
                metadata=metadata,
                location=selected_location,
                area_type=selected_area_type,
                availability_status=selected_status,
                total_sqft=total_sqft,
                bhk=bhk,
                bath=bath,
                balcony=balcony,
            )

        with col_result:
            st.markdown(
                f"""
                <div class="hero-card">
                    <div class="hero-label">Estimated Market Value · {selected_location}</div>
                    <div class="hero-price">{format_inr_full(pred)}</div>
                    <div class="hero-sub">
                        Typical 70% range: <strong>{format_inr_lakhs(low)} – {format_inr_lakhs(high)}</strong>
                        &nbsp;·&nbsp; Implied rate: <strong>₹{ppsf:,.0f} / sq. ft.</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            loc_row = location_stats[location_stats["location"] == selected_location]
            city_median_ppsf = float(cleaned_df["price_per_sqft"].median())
            if not loc_row.empty:
                loc_median_ppsf = float(loc_row["median_ppsf"].iloc[0])
                loc_count = int(loc_row["count"].iloc[0])
                diff_pct = (ppsf - loc_median_ppsf) / max(loc_median_ppsf, 1.0) * 100.0
                diff_label = f"{diff_pct:+.1f}% vs area median"
            else:
                loc_median_ppsf = city_median_ppsf
                loc_count = 0
                diff_label = "City fallback"

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_stat_card("Area Median Rate", f"₹{loc_median_ppsf:,.0f}/sqft", diff_label)
            with k2:
                render_stat_card("City Median Rate", f"₹{city_median_ppsf:,.0f}/sqft", "Bengaluru overall")
            with k3:
                render_stat_card("Area Sample Size", f"{loc_count:,}", "Cleaned listings")
            with k4:
                render_stat_card("Space / Bedroom", f"{sqft_per_bhk:,.0f} sqft", f"{bhk} BHK · {bath} Bath")

            st.markdown("##### Price vs. Area Sensitivity")
            sqft_min_curve = max(350, int(total_sqft * 0.5))
            sqft_max_curve = min(10000, max(int(total_sqft * 1.6), sqft_min_curve + 800))
            grid_sqft = np.linspace(sqft_min_curve, sqft_max_curve, 35)
            curve_rows = pd.DataFrame(
                {
                    "location": selected_location,
                    "area_type": selected_area_type,
                    "availability_status": selected_status,
                    "total_sqft": grid_sqft,
                    "bhk": bhk,
                    "bath": bath,
                    "balcony": balcony,
                    "sqft_per_bhk": grid_sqft / max(bhk, 1),
                }
            )
            curve_preds = np.clip(model.predict(curve_rows), a_min=5.0, a_max=None)

            fig_curve = go.Figure()
            # Overlay nearby actual listings in the same location & BHK
            actual_slice = cleaned_df[
                (cleaned_df["location"] == selected_location)
                & (cleaned_df["bhk"] == bhk)
                & (cleaned_df["total_sqft"].between(sqft_min_curve, sqft_max_curve))
            ]
            if not actual_slice.empty:
                fig_curve.add_trace(
                    go.Scatter(
                        x=actual_slice["total_sqft"],
                        y=actual_slice["price"],
                        mode="markers",
                        name=f"Actual {bhk} BHK listings",
                        marker=dict(size=7, opacity=0.55, color="#14b8a6"),
                        hovertemplate="Area: %{x:,.0f} sqft<br>Actual: ₹%{y:.2f} L<extra></extra>",
                    )
                )
            fig_curve.add_trace(
                go.Scatter(
                    x=grid_sqft,
                    y=curve_preds,
                    mode="lines",
                    name="Model curve",
                    line=dict(color="#3b82f6", width=3),
                    hovertemplate="Area: %{x:,.0f} sqft<br>Predicted: ₹%{y:.2f} L<extra></extra>",
                )
            )
            fig_curve.add_trace(
                go.Scatter(
                    x=[total_sqft],
                    y=[pred],
                    mode="markers",
                    name="Your property",
                    marker=dict(size=13, color="#f97316", symbol="diamond", line=dict(width=2, color="white")),
                    hovertemplate="Your property<br>Area: %{x:,.0f} sqft<br>Predicted: ₹%{y:.2f} L<extra></extra>",
                )
            )
            fig_curve.update_layout(
                height=290,
                margin=dict(l=10, r=10, t=20, b=10),
                xaxis_title="Total Area (sq. ft.)",
                yaxis_title="Price (₹ Lakhs)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified",
            )
            st.plotly_chart(fig_curve, width="stretch")

        st.markdown("#### Comparable Listings in Dataset")
        comps = get_comparables(cleaned_df, selected_location, bhk, total_sqft, limit=6)
        comps_display = comps.rename(
            columns={
                "location": "Location",
                "area_type": "Area Type",
                "availability_status": "Status",
                "bhk": "BHK",
                "bath": "Bath",
                "balcony": "Balcony",
                "total_sqft": "Total Sqft",
                "price": "Price (₹L)",
                "price_per_sqft": "₹ / sqft",
            }
        )
        st.dataframe(
            comps_display.style.format(
                {"Total Sqft": "{:,.0f}", "Price (₹L)": "₹{:.2f}", "₹ / sqft": "₹{:,.0f}"}
            ),
            width="stretch",
            hide_index=True,
        )

    # ------------------------------------------------------------------ #
    # TAB 2: MARKET EXPLORER
    # ------------------------------------------------------------------ #
    with tab_explore:
        f1, f2, f3 = st.columns([1.4, 1, 1])
        with f1:
            filter_locs = st.multiselect(
                "Filter Locations (empty = all)",
                options=locations,
                default=[],
            )
        with f2:
            bhk_options = sorted(cleaned_df["bhk"].unique().tolist())
            filter_bhk = st.multiselect("Filter BHK", options=bhk_options, default=[])
        with f3:
            filter_area = st.multiselect("Filter Area Type", options=area_types, default=[])

        filtered = cleaned_df.copy()
        if filter_locs:
            filtered = filtered[filtered["location"].isin(filter_locs)]
        if filter_bhk:
            filtered = filtered[filtered["bhk"].isin(filter_bhk)]
        if filter_area:
            filtered = filtered[filtered["area_type"].isin(filter_area)]

        if filtered.empty:
            st.warning("No listings match the current filters. Clear a filter to view market data.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_stat_card("Matching Listings", f"{len(filtered):,}")
            with m2:
                render_stat_card("Median Price", format_inr_lakhs(float(filtered["price"].median())))
            with m3:
                render_stat_card("Median Rate", f"₹{filtered['price_per_sqft'].median():,.0f}/sqft")
            with m4:
                render_stat_card("Median Area", f"{filtered['total_sqft'].median():,.0f} sqft")

            st.write("")
            g1, g2 = st.columns(2)

            with g1:
                st.markdown("##### Top Locations by Median ₹ / sq. ft.")
                top_n = st.slider("Number of locations", min_value=5, max_value=25, value=12, key="top_n_locs")
                loc_rank = (
                    filtered.groupby("location")
                    .agg(median_ppsf=("price_per_sqft", "median"), count=("price", "count"))
                    .query("count >= 5")
                    .sort_values("median_ppsf", ascending=False)
                    .head(top_n)
                    .reset_index()
                    .sort_values("median_ppsf", ascending=True)
                )
                if loc_rank.empty:
                    st.info("Select broader filters (need at least 5 listings per location to rank).")
                else:
                    fig_bar = px.bar(
                        loc_rank,
                        x="median_ppsf",
                        y="location",
                        orientation="h",
                        color="median_ppsf",
                        color_continuous_scale="Tealgrn",
                        hover_data={"count": True, "median_ppsf": ":,.0f"},
                        labels={"median_ppsf": "Median ₹ / sqft", "location": ""},
                    )
                    fig_bar.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
                    st.plotly_chart(fig_bar, width="stretch")

            with g2:
                st.markdown("##### Property Price Distribution")
                max_cap = float(np.percentile(filtered["price"], 98))
                fig_hist = px.histogram(
                    filtered[filtered["price"] <= max_cap],
                    x="price",
                    nbins=36,
                    color_discrete_sequence=["#3b82f6"],
                    labels={"price": "Price (₹ Lakhs)"},
                )
                fig_hist.update_layout(
                    height=425,
                    margin=dict(l=10, r=10, t=10, b=10),
                    yaxis_title="Listings",
                )
                st.plotly_chart(fig_hist, width="stretch")

            g3, g4 = st.columns(2)
            with g3:
                st.markdown("##### Total Area vs. Price")
                scatter_df = filtered if len(filtered) <= 2000 else filtered.sample(2000, random_state=42)
                fig_scat = px.scatter(
                    scatter_df,
                    x="total_sqft",
                    y="price",
                    color=scatter_df["bhk"].astype(str) + " BHK",
                    opacity=0.6,
                    hover_data=["location", "area_type", "bath"],
                    labels={"total_sqft": "Total Area (sqft)", "price": "Price (₹ Lakhs)", "color": "Size"},
                )
                fig_scat.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_scat, width="stretch")

            with g4:
                st.markdown("##### Rate (₹ / sqft) by Area Type")
                fig_box = px.box(
                    filtered,
                    x="area_type",
                    y="price_per_sqft",
                    color="area_type",
                    labels={"area_type": "", "price_per_sqft": "₹ / sqft"},
                )
                fig_box.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
                st.plotly_chart(fig_box, width="stretch")

    # ------------------------------------------------------------------ #
    # TAB 3: MODEL & PIPELINE
    # ------------------------------------------------------------------ #
    with tab_model:
        st.subheader("Model Comparison Leaderboard")
        comp_df = pd.DataFrame(metadata["model_comparison"])
        comp_display = comp_df.rename(
            columns={
                "model": "Model",
                "cv_r2_mean": "5-Fold CV R²",
                "cv_r2_std": "CV Std",
                "test_r2": "Holdout R²",
                "test_mae_lakhs": "MAE (₹L)",
                "test_rmse_lakhs": "RMSE (₹L)",
                "test_mape_pct": "MAPE (%)",
            }
        )
        st.dataframe(
            comp_display.style.format(
                {
                    "5-Fold CV R²": "{:.4f}",
                    "CV Std": "{:.4f}",
                    "Holdout R²": "{:.4f}",
                    "MAE (₹L)": "{:.2f}",
                    "RMSE (₹L)": "{:.2f}",
                    "MAPE (%)": "{:.2f}%",
                }
            ).highlight_max(subset=["Holdout R²"], color="rgba(16, 185, 129, 0.25)"),
            width="stretch",
            hide_index=True,
        )

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("##### Holdout R² by Model")
            fig_r2 = px.bar(
                comp_df.sort_values("test_r2"),
                x="test_r2",
                y="model",
                orientation="h",
                text="test_r2",
                color="test_r2",
                color_continuous_scale="Blues",
                labels={"test_r2": "Holdout R²", "model": ""},
            )
            fig_r2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig_r2.update_layout(height=300, margin=dict(l=10, r=40, t=10, b=10), coloraxis_showscale=False)
            st.plotly_chart(fig_r2, width="stretch")

        with c_right:
            st.markdown("##### Holdout Error (MAE vs RMSE in ₹ Lakhs)")
            err_melt = comp_df.melt(
                id_vars="model",
                value_vars=["test_mae_lakhs", "test_rmse_lakhs"],
                var_name="Metric",
                value_name="Lakhs",
            )
            err_melt["Metric"] = err_melt["Metric"].map(
                {"test_mae_lakhs": "MAE (₹L)", "test_rmse_lakhs": "RMSE (₹L)"}
            )
            fig_err = px.bar(
                err_melt,
                x="model",
                y="Lakhs",
                color="Metric",
                barmode="group",
                labels={"model": "", "Lakhs": "Error (₹ Lakhs)"},
            )
            fig_err.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_err, width="stretch")

        st.divider()
        st.subheader(f"Holdout Diagnostics · {metadata['best_model']}")
        within_10 = float((diagnostics_df["abs_pct_error"] <= 10).mean() * 100.0)
        within_20 = float((diagnostics_df["abs_pct_error"] <= 20).mean() * 100.0)
        within_30 = float((diagnostics_df["abs_pct_error"] <= 30).mean() * 100.0)
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            render_stat_card("Holdout Test Rows", f"{metadata['test_rows']:,}")
        with e2:
            render_stat_card("Within ±10%", f"{within_10:.1f}%")
        with e3:
            render_stat_card("Within ±20%", f"{within_20:.1f}%")
        with e4:
            render_stat_card("Within ±30%", f"{within_30:.1f}%")

        d1, d2 = st.columns(2)
        with d1:
            st.markdown("##### Actual vs. Predicted Prices")
            max_val = float(
                max(diagnostics_df["actual_price"].max(), diagnostics_df["predicted_price"].max())
            )
            fig_avp = px.scatter(
                diagnostics_df,
                x="actual_price",
                y="predicted_price",
                opacity=0.5,
                hover_data=["location", "bhk", "total_sqft"],
                labels={"actual_price": "Actual Price (₹L)", "predicted_price": "Predicted Price (₹L)"},
            )
            fig_avp.add_trace(
                go.Scatter(
                    x=[0, max_val],
                    y=[0, max_val],
                    mode="lines",
                    name="Perfect Fit",
                    line=dict(color="#ef4444", dash="dash", width=2),
                )
            )
            fig_avp.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_avp, width="stretch")

        with d2:
            st.markdown("##### Residual Distribution (Actual − Predicted)")
            fig_res = px.histogram(
                diagnostics_df,
                x="residual",
                nbins=45,
                color_discrete_sequence=["#14b8a6"],
                labels={"residual": "Residual (₹ Lakhs)"},
            )
            fig_res.add_vline(x=0, line_dash="dash", line_color="#ef4444")
            fig_res.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Count")
            st.plotly_chart(fig_res, width="stretch")

        st.divider()
        st.subheader("Data Cleaning Pipeline")
        steps_df = pd.DataFrame(metadata["pipeline_steps"])
        p1, p2 = st.columns([1.1, 1.2])
        with p1:
            fig_pipe = px.funnel(steps_df, x="rows", y="stage")
            fig_pipe.update_layout(height=310, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_pipe, width="stretch")
        with p2:
            st.dataframe(
                steps_df.rename(columns={"stage": "Stage", "rows": "Rows Kept", "note": "What Happened"}),
                width="stretch",
                hide_index=True,
            )

    # ------------------------------------------------------------------ #
    # TAB 4: BATCH PREDICT
    # ------------------------------------------------------------------ #
    with tab_batch:
        st.subheader("Batch Price Prediction via CSV")
        st.write(
            "Upload a CSV file to predict prices for multiple properties at once. "
            "Accepts either clean columns (`location, area_type, availability_status, total_sqft, bhk, bath, balcony`) "
            "or raw dataset columns (`location, area_type, availability, size, total_sqft, bath, balcony`)."
        )

        sample_df = pd.DataFrame(
            [
                {
                    "location": "Whitefield",
                    "area_type": "Super built-up Area",
                    "availability_status": "Ready To Move",
                    "total_sqft": 1250,
                    "bhk": 2,
                    "bath": 2,
                    "balcony": 1,
                },
                {
                    "location": "Electronic City",
                    "area_type": "Built-up Area",
                    "availability_status": "Under Construction",
                    "total_sqft": 1450,
                    "bhk": 3,
                    "bath": 2,
                    "balcony": 2,
                },
                {
                    "location": "Indira Nagar",
                    "area_type": "Super built-up Area",
                    "availability_status": "Ready To Move",
                    "total_sqft": 2100,
                    "bhk": 3,
                    "bath": 3,
                    "balcony": 2,
                },
            ]
        )
        st.download_button(
            label="⬇️ Download Sample CSV Template",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_properties.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload properties CSV", type=["csv"])
        if uploaded is not None:
            try:
                user_df = pd.read_csv(uploaded)
                scored = user_df.copy()
                valid_locs = set(locations)

                # Normalize columns flexibly
                if "availability_status" not in scored.columns and "availability" in scored.columns:
                    scored["availability_status"] = scored["availability"].apply(parse_availability_status)
                elif "availability_status" in scored.columns:
                    scored["availability_status"] = scored["availability_status"].apply(parse_availability_status)
                else:
                    scored["availability_status"] = "Ready To Move"

                if "bhk" not in scored.columns and "size" in scored.columns:
                    scored["bhk"] = scored["size"].apply(parse_bhk)
                else:
                    scored["bhk"] = pd.to_numeric(scored.get("bhk"), errors="coerce")

                scored["total_sqft_parsed"] = scored["total_sqft"].apply(parse_total_sqft)
                scored["area_type_clean"] = scored.get("area_type", default_area).apply(normalize_whitespace)
                scored["location_clean"] = (
                    scored.get("location", "Other")
                    .apply(normalize_whitespace)
                    .apply(lambda x: x if x in valid_locs else "Other")
                )
                scored["bath_clean"] = pd.to_numeric(scored.get("bath", 2), errors="coerce").fillna(2)
                scored["balcony_clean"] = pd.to_numeric(scored.get("balcony", 1), errors="coerce").fillna(1)

                valid_mask = scored["bhk"].notna() & scored["total_sqft_parsed"].notna() & (scored["total_sqft_parsed"] > 0) & (scored["bhk"] > 0)

                if not valid_mask.any():
                    st.error("No valid rows found. Ensure `total_sqft` and `bhk` (or `size`) have valid values.")
                else:
                    batch_X = pd.DataFrame(
                        {
                            "location": scored.loc[valid_mask, "location_clean"],
                            "area_type": scored.loc[valid_mask, "area_type_clean"],
                            "availability_status": scored.loc[valid_mask, "availability_status"],
                            "total_sqft": scored.loc[valid_mask, "total_sqft_parsed"].astype(float),
                            "bhk": scored.loc[valid_mask, "bhk"].astype(int),
                            "bath": scored.loc[valid_mask, "bath_clean"].astype(int),
                            "balcony": scored.loc[valid_mask, "balcony_clean"].astype(int),
                            "sqft_per_bhk": scored.loc[valid_mask, "total_sqft_parsed"].astype(float)
                            / scored.loc[valid_mask, "bhk"].astype(float),
                        }
                    )
                    preds = np.clip(model.predict(batch_X), a_min=5.0, a_max=None)
                    interval = metadata["prediction_interval"]

                    out_df = user_df.copy()
                    out_df["predicted_price_lakhs"] = np.nan
                    out_df["range_low_lakhs"] = np.nan
                    out_df["range_high_lakhs"] = np.nan
                    out_df["predicted_ppsf"] = np.nan

                    out_df.loc[valid_mask, "predicted_price_lakhs"] = np.round(preds, 2)
                    out_df.loc[valid_mask, "range_low_lakhs"] = np.round(preds * float(interval["low_multiplier"]), 2)
                    out_df.loc[valid_mask, "range_high_lakhs"] = np.round(preds * float(interval["high_multiplier"]), 2)
                    out_df.loc[valid_mask, "predicted_ppsf"] = np.round(
                        preds * 100000.0 / batch_X["total_sqft"].to_numpy(), 0
                    )

                    st.success(
                        f"Scored **{int(valid_mask.sum()):,}** of **{len(user_df):,}** rows "
                        f"(median estimate: **{format_inr_lakhs(float(np.median(preds)))}**)."
                    )
                    st.dataframe(out_df, width="stretch", hide_index=True)
                    st.download_button(
                        label="⬇️ Download Scored CSV",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="bengaluru_price_predictions.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Could not process uploaded CSV: {exc}")


if __name__ == "__main__":
    main()
