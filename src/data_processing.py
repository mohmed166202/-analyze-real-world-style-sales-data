"""Data loading and preprocessing utilities for Oil Sales dataset.

Responsibilities:
- Load dataset from CSV
- Inspect and clean data (missing values, outliers, types, naming)
- Produce a structured cleaning summary
"""

from __future__ import annotations

from typing import Dict, Any, Tuple, List

import numpy as np
import pandas as pd


NUMERIC_IMPUTE_STRATEGY = "mean"  # mean for numeric
CATEGORICAL_IMPUTE_STRATEGY = "mode"  # mode for categorical


def load_dataset(path: str) -> pd.DataFrame:
    """Load the CSV dataset into a pandas DataFrame.

    Args:
        path: Path to CSV file.

    Returns:
        Loaded DataFrame.
    """
    return pd.read_csv(path)


def _standardize_text_columns(df: pd.DataFrame, text_columns: List[str]) -> pd.DataFrame:
    """Strip spaces and unify case for categorical/text columns.

    Args:
        df: Input DataFrame.
        text_columns: List of columns considered textual/categorical.

    Returns:
        DataFrame with normalized text columns.
    """
    for col in text_columns:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .str.replace(r"\s+", " ", regex=True)
                .str.lower()
            )
    return df


def _convert_numeric(df: pd.DataFrame, numeric_like: List[str]) -> pd.DataFrame:
    """Ensure numeric conversions for given columns.

    Non-convertible values become NaN.
    """
    for col in numeric_like:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _impute_missing(df: pd.DataFrame, cleaning_artifacts: Dict[str, Any]) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    # Numeric imputation
    num_impute_values = {}
    num_impute_counts = {}
    for col in numeric_cols:
        before_missing = int(df[col].isna().sum())
        if NUMERIC_IMPUTE_STRATEGY == "mean":
            num_impute_values[col] = df[col].mean()
        elif NUMERIC_IMPUTE_STRATEGY == "median":
            num_impute_values[col] = df[col].median()
        else:
            num_impute_values[col] = df[col].mean()
        df[col] = df[col].fillna(num_impute_values[col])
        num_impute_counts[col] = before_missing

    # Categorical imputation
    cat_impute_values = {}
    cat_impute_counts = {}
    for col in categorical_cols:
        mode_val = df[col].mode(dropna=True)
        mode_val = mode_val.iloc[0] if not mode_val.empty else "unknown"
        cat_impute_values[col] = mode_val
        before_missing = int(df[col].isna().sum())
        df[col] = df[col].fillna(mode_val)
        cat_impute_counts[col] = before_missing

    cleaning_artifacts["numeric_imputations"] = num_impute_values
    cleaning_artifacts["categorical_imputations"] = cat_impute_values
    cleaning_artifacts["numeric_impute_counts"] = num_impute_counts
    cleaning_artifacts["categorical_impute_counts"] = cat_impute_counts
    return df


def _cap_outliers_iqr(df: pd.DataFrame, cleaning_artifacts: Dict[str, Any]) -> pd.DataFrame:
    """Cap/floor outliers using IQR for numeric columns.

    Applies winsorization at [Q1 - 1.5*IQR, Q3 + 1.5*IQR].
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    outlier_bounds: Dict[str, Tuple[float, float]] = {}
    clipped_counts: Dict[str, int] = {}
    for col in numeric_cols:
        if col == "month":
            # Skip month (handled via [1, 12] clamp)
            continue
        series = df[col]
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_bounds[col] = (float(lower), float(upper))
        clipped = series.clip(lower=lower, upper=upper)
        clipped_counts[col] = int((clipped != series).sum())
        df[col] = clipped
    cleaning_artifacts["outlier_bounds_iqr"] = outlier_bounds
    cleaning_artifacts["clipped_counts"] = clipped_counts
    return df


def _fix_unrealistic_entries(df: pd.DataFrame, cleaning_artifacts: Dict[str, Any]) -> pd.DataFrame:
    """Fix unrealistic entries like negative prices or zero volumes.

    Strategy:
    - Negative numeric values are set to NaN then imputed later.
    - Explicitly track zero volume rows (flag and keep) to analyze anomalies.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    negative_counts: Dict[str, int] = {}
    for col in numeric_cols:
        neg_mask = df[col] < 0
        negative_counts[col] = int(neg_mask.sum())
        df.loc[neg_mask, col] = np.nan

    # Volume specific handling if present
    zero_volume_flag = None
    for candidate in ["volume_sales", "volume", "qty", "quantity"]:
        if candidate in df.columns:
            zero_volume_flag = f"{candidate}_is_zero"
            df[zero_volume_flag] = (df[candidate] == 0).astype(int)
            break

    cleaning_artifacts["negative_value_counts"] = negative_counts
    if zero_volume_flag:
        cleaning_artifacts["zero_volume_flag_column"] = zero_volume_flag
        cleaning_artifacts["zero_volume_rows"] = int(df[zero_volume_flag].sum())
    return df


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean dataset with robust strategies.

    Steps:
    - Normalize categorical naming
    - Enforce numeric conversions for likely numeric columns
    - Fix unrealistic entries (negatives -> NaN)
    - Impute missing values (mean/mode)
    - Cap outliers via IQR

    Returns:
        cleaned_df, cleaning_artifacts
    """
    cleaning_artifacts: Dict[str, Any] = {"issues": []}

    df = df.copy()

    # Identify likely columns based on common dataset fields
    maybe_text = [
        "city",
        "brand",
        "manufacturer",
        "product_class",
        "class",
        "store",
    ]
    text_columns = [c for c in maybe_text if c in df.columns]
    df = _standardize_text_columns(df, text_columns)

    numeric_like = [
        "price_bracket",
        "year",
        "month",
        "value_sales",
        "volume_sales",
        "price",
        "size",
    ]
    numeric_like = [c for c in numeric_like if c in df.columns]
    df = _convert_numeric(df, numeric_like)

    # Record dtypes before cleaning
    cleaning_artifacts["dtypes_before"] = {c: str(t) for c, t in df.dtypes.items()}
    cleaning_artifacts["rows_before"] = int(len(df))

    # Basic issues snapshot
    cleaning_artifacts["missing_counts_before"] = df.isna().sum().to_dict()
    cleaning_artifacts["duplicates_before"] = int(df.duplicated().sum())

    # Remove exact duplicate rows
    df = df.drop_duplicates(keep="first")

    # Clamp month to [1, 12] if present
    if "month" in df.columns:
        df["month"] = df["month"].clip(lower=1, upper=12)

    # Drop columns that are entirely missing (all NaN)
    all_missing_cols = [c for c in df.columns if df[c].isna().all()]
    if all_missing_cols:
        cleaning_artifacts["dropped_all_missing"] = list(all_missing_cols)
        df = df.drop(columns=all_missing_cols)

    # Unrealistic entries, then impute
    df = _fix_unrealistic_entries(df, cleaning_artifacts)
    df = _impute_missing(df, cleaning_artifacts)

    # Outliers
    df = _cap_outliers_iqr(df, cleaning_artifacts)

    # Enforce non-negativity floors for economic quantities
    for col in ["average_price", "price", "value_sales", "volume_sales"]:
        if col in df.columns:
            before_col = df[col].copy()
            df[col] = df[col].clip(lower=0)
            extra_changed = int((before_col != df[col]).sum())
            if extra_changed:
                extra = cleaning_artifacts.setdefault("clipped_counts_extra", {})
                extra[col] = extra.get(col, 0) + extra_changed

    # After cleaning snapshots
    cleaning_artifacts["missing_counts_after"] = df.isna().sum().to_dict()
    cleaning_artifacts["duplicates_after"] = int(df.duplicated().sum())
    cleaning_artifacts["dtypes_after"] = {c: str(t) for c, t in df.dtypes.items()}
    cleaning_artifacts["rows_after"] = int(len(df))

    return df, cleaning_artifacts


def build_cleaning_summary(artifacts: Dict[str, Any]) -> pd.DataFrame:
    """Build a summary table describing columns cleaned, issues, and fixes.

    The table will include:
    - Per-column dtype changes
    - Global issues (missing, duplicates, negatives, zero volumes)
    - Fixes applied (imputations, outlier bounds)
    """
    records = []

    # Dtype changes
    before = artifacts.get("dtypes_before", {})
    after = artifacts.get("dtypes_after", {})
    for col in sorted(set(before.keys()) | set(after.keys())):
        records.append({
            "section": "dtype_changes",
            "column": col,
            "detail": f"{before.get(col)} -> {after.get(col)}",
        })

    # Missing values before/after
    miss_b = artifacts.get("missing_counts_before", {})
    miss_a = artifacts.get("missing_counts_after", {})
    for col in sorted(set(miss_b.keys()) | set(miss_a.keys())):
        records.append({
            "section": "missing_values",
            "column": col,
            "detail": f"before={miss_b.get(col, 0)} after={miss_a.get(col, 0)}",
        })

    # Imputed fractions
    rows_before = max(artifacts.get("rows_before", 1), 1)
    num_counts = artifacts.get("numeric_impute_counts", {})
    cat_counts = artifacts.get("categorical_impute_counts", {})
    for col, cnt in {**num_counts, **cat_counts}.items():
        frac = float(cnt) / float(rows_before)
        records.append({
            "section": "imputed_fraction",
            "column": col,
            "detail": f"{cnt} filled (~{frac:.3f})",
        })

    # Duplicates
    records.append({
        "section": "duplicates",
        "column": "__all__",
        "detail": f"before={artifacts.get('duplicates_before', 0)} after={artifacts.get('duplicates_after', 0)}",
    })

    # Negative values encountered
    neg = artifacts.get("negative_value_counts", {})
    for col, cnt in neg.items():
        if cnt:
            records.append({
                "section": "negatives_fixed",
                "column": col,
                "detail": f"{cnt} negatives -> set to NaN then imputed",
            })

    # Zero volume flag
    if artifacts.get("zero_volume_flag_column"):
        records.append({
            "section": "zero_volume",
            "column": artifacts["zero_volume_flag_column"],
            "detail": f"rows={artifacts.get('zero_volume_rows', 0)}",
        })

    # Imputations applied
    num_imp = artifacts.get("numeric_imputations", {})
    for col, val in num_imp.items():
        records.append({
            "section": "imputation_numeric",
            "column": col,
            "detail": f"filled with {NUMERIC_IMPUTE_STRATEGY}={val}",
        })
    cat_imp = artifacts.get("categorical_imputations", {})
    for col, val in cat_imp.items():
        records.append({
            "section": "imputation_categorical",
            "column": col,
            "detail": f"filled with mode='{val}'",
        })

    # Outlier bounds
    bounds = artifacts.get("outlier_bounds_iqr", {})
    for col, (lo, hi) in bounds.items():
        records.append({
            "section": "outlier_capping_iqr",
            "column": col,
            "detail": f"clipped to [{lo:.3f}, {hi:.3f}]",
        })

    # Clipped counts and fractions
    clipped_counts = artifacts.get("clipped_counts", {})
    extra_counts = artifacts.get("clipped_counts_extra", {})
    rows_after = max(artifacts.get("rows_after", 1), 1)
    for col, cnt in {**clipped_counts, **extra_counts}.items():
        frac = float(cnt) / float(rows_after)
        records.append({
            "section": "clipped_fraction",
            "column": col,
            "detail": f"{cnt} rows clipped (~{frac:.3f})",
        })

    # All-missing dropped features
    for col in artifacts.get("dropped_all_missing", []) or []:
        records.append({
            "section": "dropped_all_missing",
            "column": col,
            "detail": "removed from dataset (all values missing)",
        })

    summary_df = pd.DataFrame.from_records(records, columns=["section", "column", "detail"]).sort_values(["section", "column"]).reset_index(drop=True)
    return summary_df


