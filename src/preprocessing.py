"""Data cleaning, unit conversion, and outlier filtering for Bengaluru housing data."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

UNIT_TO_SQFT = {
    "sq. meter": 10.7639,
    "sq. yards": 9.0,
    "acres": 43560.0,
    "cents": 435.6,
    "guntha": 1089.0,
    "perch": 272.25,
    "grounds": 2400.0,
}

_UNIT_PATTERN = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(sq\.\s*meter|sq\.\s*yards|acres|cents|guntha|perch|grounds)\s*$",
    re.IGNORECASE,
)


def normalize_whitespace(value: Any) -> str:
    """Collapse repeated whitespace and strip leading/trailing spaces."""
    if pd.isna(value):
        return ""
    return " ".join(str(value).split())


def parse_total_sqft(value: Any) -> float:
    """Parse numeric total_sqft, averaging ranges and converting area units to sqft."""
    if pd.isna(value):
        return np.nan
    text = normalize_whitespace(value)
    if not text:
        return np.nan

    # Plain number
    try:
        return float(text)
    except ValueError:
        pass

    # Range like "2100 - 2850"
    if "-" in text:
        parts = text.split("-")
        if len(parts) == 2:
            try:
                low = float(parts[0].strip())
                high = float(parts[1].strip())
                return (low + high) / 2.0
            except ValueError:
                return np.nan

    # Known area units like "34.46Sq. Meter", "5.31Acres"
    match = _UNIT_PATTERN.match(text)
    if match:
        amount = float(match.group(1))
        unit_key = re.sub(r"\s+", " ", match.group(2).lower())
        factor = UNIT_TO_SQFT.get(unit_key)
        if factor is not None:
            return amount * factor

    return np.nan


def parse_bhk(size_value: Any) -> float:
    """Extract integer BHK/bedroom count from size strings like '2 BHK', '4 Bedroom', '1 RK'."""
    if pd.isna(size_value):
        return np.nan
    match = re.match(r"^\s*(\d+)", str(size_value))
    if match:
        return float(match.group(1))
    return np.nan


def parse_availability_status(value: Any) -> str:
    """Bucket raw availability text into a stable status label."""
    text = normalize_whitespace(value).lower()
    if text in {"ready to move", "immediate possession"}:
        return "Ready To Move"
    return "Under Construction"


def remove_price_per_sqft_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows within [mean - std, mean + std] of price_per_sqft per location."""
    kept_frames: list[pd.DataFrame] = []
    for _, group in df.groupby("location"):
        if len(group) < 5:
            kept_frames.append(group)
            continue
        mean = group["price_per_sqft"].mean()
        std = group["price_per_sqft"].std()
        filtered = group[
            (group["price_per_sqft"] >= mean - std)
            & (group["price_per_sqft"] <= mean + std)
        ]
        kept_frames.append(filtered if not filtered.empty else group)
    return pd.concat(kept_frames, ignore_index=True)


def remove_bhk_inversion_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove entries where an N-BHK is priced per sqft below the mean of (N-1)-BHK in the same location."""
    exclude_indices: list[int] = []
    for _, location_df in df.groupby("location"):
        bhk_stats: dict[int, dict[str, float]] = {}
        for bhk, bhk_df in location_df.groupby("bhk"):
            bhk_stats[int(bhk)] = {
                "mean": float(bhk_df["price_per_sqft"].mean()),
                "std": float(bhk_df["price_per_sqft"].std()),
                "count": float(len(bhk_df)),
            }
        for bhk, bhk_df in location_df.groupby("bhk"):
            prev_stats = bhk_stats.get(int(bhk) - 1)
            if prev_stats and prev_stats["count"] > 5:
                bad = bhk_df[bhk_df["price_per_sqft"] < prev_stats["mean"]]
                exclude_indices.extend(bad.index.tolist())
    return df.drop(index=exclude_indices).reset_index(drop=True)


def clean_dataset(
    raw_df: pd.DataFrame,
    min_location_count: int = 10,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[str]]:
    """Run full cleaning pipeline and return (cleaned_df, pipeline_steps, valid_locations)."""
    steps: list[dict[str, Any]] = []

    def record(stage: str, frame: pd.DataFrame, note: str) -> None:
        steps.append({"stage": stage, "rows": int(len(frame)), "note": note})

    df = raw_df.copy()
    record("Raw dataset loaded", df, "Original uploaded CSV rows")

    # Normalize text columns
    df["area_type"] = df["area_type"].apply(normalize_whitespace)
    df["availability_status"] = df["availability"].apply(parse_availability_status)
    df["location"] = df["location"].apply(normalize_whitespace)

    # Parse numeric features
    df["bhk"] = df["size"].apply(parse_bhk)
    df["total_sqft"] = df["total_sqft"].apply(parse_total_sqft)
    df["bath"] = pd.to_numeric(df["bath"], errors="coerce")
    df["balcony"] = pd.to_numeric(df["balcony"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # Drop rows missing core target/features
    df = df.dropna(subset=["location", "bhk", "total_sqft", "bath", "price"])
    df = df[df["location"] != ""]
    df = df[(df["total_sqft"] > 0) & (df["price"] > 0) & (df["bhk"] > 0) & (df["bath"] > 0)]
    record(
        "Core parsing & missing removal",
        df,
        "Converted sqft ranges/units, extracted BHK, dropped missing location/size/sqft/bath/price",
    )

    # Impute balcony using median per BHK (fallback to global median)
    global_balcony_median = float(df["balcony"].median()) if not df["balcony"].isna().all() else 1.0
    bhk_balcony_medians = df.groupby("bhk")["balcony"].transform("median")
    df["balcony"] = df["balcony"].fillna(bhk_balcony_medians).fillna(global_balcony_median)

    df["bhk"] = df["bhk"].astype(int)
    df["bath"] = df["bath"].astype(int)
    df["balcony"] = df["balcony"].astype(int)

    # Collapse rare locations into 'Other' (case-insensitive grouping)
    loc_lower = df["location"].str.lower()
    canonical_map = (
        df.groupby(loc_lower)["location"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    df["location"] = loc_lower.map(canonical_map)
    loc_counts = df["location"].value_counts()
    rare_locations = loc_counts[loc_counts <= min_location_count].index
    df["location"] = df["location"].where(~df["location"].isin(rare_locations), "Other")
    valid_locations = sorted(df["location"].unique().tolist())

    # Engineer derived metrics
    df["sqft_per_bhk"] = df["total_sqft"] / df["bhk"]
    df["price_per_sqft"] = (df["price"] * 100000.0) / df["total_sqft"]

    # Remove extreme dimensional anomalies (< 300 sqft per BHK or > 2000 sqft per BHK)
    df = df[(df["sqft_per_bhk"] >= 300) & (df["sqft_per_bhk"] <= 2000)]
    record(
        "Bedroom area sanity filter",
        df,
        "Kept properties with 300 to 2,000 sqft per BHK",
    )

    # Remove excessive bathroom outliers (keep bath <= bhk + 2)
    df = df[df["bath"] <= df["bhk"] + 2]
    record(
        "Bathroom ratio filter",
        df,
        "Kept properties where bathrooms <= BHK + 2",
    )

    # Remove extreme BHK counts (> 10) for stable UI/modeling
    df = df[df["bhk"] <= 10].copy()

    # Remove per-location price/sqft outliers (1 std dev around location mean)
    df = remove_price_per_sqft_outliers(df)
    record(
        "Location price/sqft outlier filter",
        df,
        "Kept listings within 1 standard deviation of each location's mean price/sqft",
    )

    # Remove BHK price inversion outliers per location
    df = remove_bhk_inversion_outliers(df)
    record(
        "BHK pricing consistency filter",
        df,
        "Removed N-BHK listings priced/sqft below mean (N-1)-BHK in the same location",
    )

    # Final feature selection (keep price_per_sqft/society flag only for analytics)
    df["sqft_per_bhk"] = df["total_sqft"] / df["bhk"]
    df["price_per_sqft"] = (df["price"] * 100000.0) / df["total_sqft"]
    keep_cols = [
        "location",
        "area_type",
        "availability_status",
        "total_sqft",
        "bhk",
        "bath",
        "balcony",
        "sqft_per_bhk",
        "price_per_sqft",
        "price",
    ]
    df = df[keep_cols].reset_index(drop=True)
    return df, steps, valid_locations


def prepare_inference_frame(
    location: str,
    area_type: str,
    availability_status: str,
    total_sqft: float,
    bhk: int,
    bath: int,
    balcony: int,
    valid_locations: set[str] | None = None,
) -> pd.DataFrame:
    """Build a single-row or validated DataFrame matching model input schema."""
    loc = normalize_whitespace(location)
    if valid_locations is not None and loc not in valid_locations:
        loc = "Other"
    sqft_val = float(total_sqft)
    bhk_val = int(bhk)
    return pd.DataFrame(
        [
            {
                "location": loc,
                "area_type": normalize_whitespace(area_type),
                "availability_status": parse_availability_status(availability_status),
                "total_sqft": sqft_val,
                "bhk": bhk_val,
                "bath": int(bath),
                "balcony": int(balcony),
                "sqft_per_bhk": sqft_val / max(bhk_val, 1),
            }
        ]
    )
