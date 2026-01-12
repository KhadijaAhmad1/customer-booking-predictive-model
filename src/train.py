"""Train a booking prediction model.

- Loads `data/customer_booking.csv` (or a path you provide)
- Creates a few lightweight engineered features
- Trains an interpretable model (default: Logistic Regression with One-Hot encoding)
- Runs cross-validation and exports metrics
- Computes permutation importance on a holdout set and exports a chart

Usage:
  python -m src.train --data data/customer_booking.csv --outdir outputs
  python -m src.train --data data/customer_booking.csv --outdir outputs --model random_forest
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import matplotlib.pyplot as plt


TARGET_COL = "booking_complete"


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add simple, domain-relevant engineered features."""
    df = df.copy()
    # Route is a 6-character string like 'AKLDEL' (origin+dest)
    if "route" in df.columns:
        df["route_origin"] = df["route"].astype(str).str[:3]
        df["route_dest"] = df["route"].astype(str).str[3:]
    return df


def build_pipeline(cat_cols: List[str], num_cols: List[str], model_name: str = "logistic") -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cat_cols),
            ("num", StandardScaler(), num_cols),
        ],
        remainder="drop",
    )

    model_name = (model_name or "logistic").lower().strip()

    if model_name == "logistic":
        model = LogisticRegression(
            solver="saga",
            max_iter=1000,
            n_jobs=-1,
            class_weight="balanced",
        )
    elif model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            max_features="sqrt",
        )
    elif model_name == "extra_trees":
        model = ExtraTreesClassifier(
            n_estimators=400,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
            min_samples_leaf=2,
            max_features="sqrt",
        )
    else:
        raise ValueError(
            "Unknown --model. Use one of: logistic, random_forest, extra_trees"
        )

    return Pipeline([("preprocess", preprocess), ("model", model)])


def cross_val_metrics(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, seed: int = 42) -> Dict:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    scoring = {
        "roc_auc": "roc_auc",
        "avg_precision": "average_precision",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
        "accuracy": "accuracy",
    }

    res = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=1, return_train_score=False)
    return {
        m: {"mean": float(np.mean(res[f"test_{m}"])), "std": float(np.std(res[f"test_{m}"]))}
        for m in scoring
    }


def permutation_importance_auc(
    pipe: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    baseline_auc: float,
    baseline_ap: float,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    imps = []
    for col in X_test.columns:
        Xp = X_test.copy()
        Xp[col] = rng.permutation(Xp[col].values)
        p = pipe.predict_proba(Xp)[:, 1]
        imps.append(
            {
                "variable": col,
                "auc_drop": float(baseline_auc - roc_auc_score(y_test, p)),
                "ap_drop": float(baseline_ap - average_precision_score(y_test, p)),
            }
        )
    return pd.DataFrame(imps).sort_values("auc_drop", ascending=False)


def plot_importance(df_imp: pd.DataFrame, outpath: str, top_n: int = 10) -> None:
    top = df_imp.head(top_n).iloc[::-1]  # reverse for barh bottom->top
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(top["variable"], top["auc_drop"])
    ax.set_xlabel("Drop in ROC AUC when feature is permuted (higher = more important)")
    ax.set_title("Permutation importance (holdout set)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(outpath, dpi=200)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join("data", "customer_booking.csv"))
    parser.add_argument("--outdir", default="outputs")
    parser.add_argument(
        "--model",
        default="logistic",
        choices=["logistic", "random_forest", "extra_trees"],
        help="Model type to train. Logistic is fastest/most explainable; forests may take longer.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.data, encoding="latin1")
    df = add_engineered_features(df)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataset")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if X[c].dtype != "object"]

    pipe = build_pipeline(cat_cols, num_cols, model_name=args.model)

    # Cross-validation
    cv_summary = cross_val_metrics(pipe, X, y, seed=args.seed)

    # Holdout set evaluation + permutation importance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.seed
    )
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    holdout = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "avg_precision": float(average_precision_score(y_test, proba)),
        "positive_rate": float(y.mean()),
        "n_rows": int(len(df)),
    }

    df_imp = permutation_importance_auc(
        pipe,
        X_test=X_test,
        y_test=y_test,
        baseline_auc=holdout["roc_auc"],
        baseline_ap=holdout["avg_precision"],
        seed=args.seed,
    )
    df_imp.to_csv(os.path.join(args.outdir, "permutation_importance.csv"), index=False)
    plot_importance(df_imp, os.path.join(args.outdir, "feature_importance_auc.png"), top_n=10)

    with open(os.path.join(args.outdir, "metrics.json"), "w") as f:
        json.dump({"cv": cv_summary, "holdout": holdout}, f, indent=2)

    print("\nCross-validation (3-fold) summary:")
    for k, v in cv_summary.items():
        print(f"  {k:>13}: {v['mean']:.4f} ± {v['std']:.4f}")

    print("\nHoldout summary:")
    for k, v in holdout.items():
        if isinstance(v, float):
            print(f"  {k:>13}: {v:.4f}")
        else:
            print(f"  {k:>13}: {v}")

    print("\nTop drivers (AUC drop on holdout when permuted):")
    print(df_imp.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
