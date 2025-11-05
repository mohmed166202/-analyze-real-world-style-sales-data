"""Model training and evaluation for regression and classification tasks."""

from __future__ import annotations

import os
from typing import Dict, Any, Tuple, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import joblib


def _split_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    target_col = "value_sales"
    if target_col not in df.columns:
        raise ValueError("Required column 'value_sales' not found for modeling.")
    y = df[target_col]
    X = df.drop(columns=[target_col])
    # Drop columns that are entirely missing to avoid imputer warnings
    X = X.loc[:, X.notna().any(axis=0)]
    return X, y


def _identify_feature_types(X: pd.DataFrame) -> tuple[List[str], List[str]]:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    # Drop numeric columns that are entirely missing to avoid imputer warnings
    numeric_cols = [c for c in numeric_cols if X[c].notna().any()]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols


def _make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols, categorical_cols = _identify_feature_types(X)

    numeric_transformer = SimpleImputer(strategy="median")
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def _evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def train_and_evaluate_models(df: pd.DataFrame, models_dir: str, plots_dir: str) -> Dict[str, Any]:
    """Train baseline regression and classification models and persist the best.

    Returns a dictionary with metrics and saved model paths.
    """
    os.makedirs(models_dir, exist_ok=True)

    X, y_reg = _split_features(df)
    preprocessor = _make_preprocessor(X)

    # Regression (random 80/20 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )

    reg_models = {
        "linear_regression": LinearRegression(),
        "random_forest_regressor": RandomForestRegressor(n_estimators=200, random_state=42),
    }
    reg_results: Dict[str, Any] = {}
    best_reg: tuple[str, float, str] | None = None

    for name, estimator in reg_models.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        metrics = _evaluate_regression(y_test.values, preds)
        model_path = os.path.join(models_dir, f"{name}.joblib")
        joblib.dump(pipe, model_path)
        reg_results[name] = {"metrics": metrics, "model_path": model_path}
        # Select best by RMSE (lower better)
        if best_reg is None or metrics["rmse"] < best_reg[1]:
            best_reg = (name, metrics["rmse"], model_path)

    # Classification: High vs Low sales by median split
    median_val = float(df["value_sales"].median())
    y_cls = (df["value_sales"] >= median_val).astype(int)
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X, y_cls, test_size=0.2, random_state=42
    )

    cls_models = {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest_classifier": RandomForestClassifier(n_estimators=300, random_state=42),
    }
    cls_results: Dict[str, Any] = {}
    best_cls: tuple[str, float, str] | None = None

    for name, estimator in cls_models.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", estimator)])
        pipe.fit(Xc_train, yc_train)
        preds = pipe.predict(Xc_test)
        metrics = _evaluate_classification(yc_test.values, preds)
        model_path = os.path.join(models_dir, f"{name}.joblib")
        joblib.dump(pipe, model_path)
        cls_results[name] = {"metrics": metrics, "model_path": model_path}
        # Select best by F1 (higher better)
        if best_cls is None or metrics["f1"] > best_cls[1]:
            best_cls = (name, metrics["f1"], model_path)

    results: Dict[str, Any] = {
        "regression": {
            "models": reg_results,
            "best": {
                "name": best_reg[0] if best_reg else None,
                "criterion": "rmse",
                "score": best_reg[1] if best_reg else None,
                "model_path": best_reg[2] if best_reg else None,
            },
        },
        "classification": {
            "models": cls_results,
            "best": {
                "name": best_cls[0] if best_cls else None,
                "criterion": "f1",
                "score": best_cls[1] if best_cls else None,
                "model_path": best_cls[2] if best_cls else None,
            },
        },
        "median_value_sales": median_val,
    }

    # Time-based evaluation: last month holdout + TimeSeriesSplit CV (if year/month available)
    if {"year", "month"}.issubset(df.columns):
        df_dates = df.copy()
        df_dates["date"] = pd.to_datetime(
            dict(year=df_dates["year"].astype(int), month=df_dates["month"].astype(int), day=1)
        )
        # Build aligned feature/target frames
        X_all, y_all = _split_features(df_dates)
        X_all["__date__"] = df_dates["date"].values
        # Holdout: last calendar month in data
        last_date = X_all["__date__"].max()
        mask_holdout = X_all["__date__"] == last_date
        X_tr, X_ho = X_all.loc[~mask_holdout].drop(columns=["__date__"]), X_all.loc[mask_holdout].drop(columns=["__date__"])
        y_tr, y_ho = y_all.loc[~mask_holdout], y_all.loc[mask_holdout]

        # Use the best regression estimator for holdout scoring
        best_reg_name = results["regression"]["best"]["name"]
        best_reg_est = reg_models.get(best_reg_name, RandomForestRegressor(n_estimators=200, random_state=42))
        pipe_reg = Pipeline(steps=[("prep", preprocessor), ("model", best_reg_est)])
        pipe_reg.fit(X_tr, y_tr)
        pred_ho = pipe_reg.predict(X_ho)
        holdout_metrics = _evaluate_regression(y_ho.values, pred_ho)

        # TimeSeriesSplit CV on regression
        tscv = TimeSeriesSplit(n_splits=3)
        # Sort by date for reproducibility
        order = X_all["__date__"].argsort()
        X_sorted = X_all.iloc[order].drop(columns=["__date__"])
        y_sorted = y_all.iloc[order]
        cv_scores = []
        for tr_idx, te_idx in tscv.split(X_sorted):
            Xtr, Xte = X_sorted.iloc[tr_idx], X_sorted.iloc[te_idx]
            ytr, yte = y_sorted.iloc[tr_idx], y_sorted.iloc[te_idx]
            model = Pipeline(steps=[("prep", preprocessor), ("model", RandomForestRegressor(n_estimators=200, random_state=42))])
            model.fit(Xtr, ytr)
            preds = model.predict(Xte)
            cv_scores.append(_evaluate_regression(yte.values, preds))

        results["time_based_eval"] = {
            "holdout_month": str(last_date.date()),
            "holdout_metrics": holdout_metrics,
            "tscv_n_splits": 3,
            "tscv_metrics": cv_scores,
        }

    # Optional: Volume regression track if volume_sales exists
    if "volume_sales" in df.columns:
        y_vol = df["volume_sales"]
        Xv_train, Xv_test, yv_train, yv_test = train_test_split(
            X, y_vol, test_size=0.2, random_state=42
        )
        vol_models = {
            "linear_regression": LinearRegression(),
            "random_forest_regressor": RandomForestRegressor(n_estimators=200, random_state=42),
        }
        vol_results: Dict[str, Any] = {}
        best_vol: tuple[str, float, str] | None = None
        for name, estimator in vol_models.items():
            pipe = Pipeline(steps=[("prep", preprocessor), ("model", estimator)])
            pipe.fit(Xv_train, yv_train)
            preds = pipe.predict(Xv_test)
            metrics = _evaluate_regression(yv_test.values, preds)
            model_path = os.path.join(models_dir, f"volume_{name}.joblib")
            joblib.dump(pipe, model_path)
            vol_results[name] = {"metrics": metrics, "model_path": model_path}
            if best_vol is None or metrics["rmse"] < best_vol[1]:
                best_vol = (name, metrics["rmse"], model_path)

        results["regression_volume"] = {
            "models": vol_results,
            "best": {
                "name": best_vol[0] if best_vol else None,
                "criterion": "rmse",
                "score": best_vol[1] if best_vol else None,
                "model_path": best_vol[2] if best_vol else None,
            },
        }

    return results


