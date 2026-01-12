# Customer Booking Prediction (Airline Holidays)

This repository contains an end-to-end workflow to **predict whether a customer completes a booking** (`booking_complete`) using the provided customer booking dataset.

## What’s included
- **Python pipeline**: data prep → model training → cross-validation → evaluation → feature importance
- **Interpretable model**: Logistic Regression with One-Hot encoding (easy to explain variable impact)
- **Outputs**: metrics, permutation-importance plot, and a one-slide manager summary deck

## Repo structure
```
.
├─ data/                      # Place customer_booking.csv here (gitignored)
├─ notebooks/                 # Optional EDA notebook(s)
├─ src/
│  └─ train.py                # Main training + evaluation script
├─ outputs/                   # Auto-generated results (metrics + plots)
└─ slides/                    # One-slide manager summary (.pptx)
```

## Quickstart

### 1) Create a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

### 2) Add the dataset
Copy `customer_booking.csv` into:
```
data/customer_booking.csv
```

### 3) Run training + evaluation
```bash
python -m src.train --data data/customer_booking.csv --outdir outputs
```

This will create:
- `outputs/metrics.json` (CV + holdout metrics)
- `outputs/permutation_importance.csv`
- `outputs/feature_importance_auc.png`

## Method summary
- Class balance: ~15% bookings completed.
- Cross-validation uses **Stratified 3-fold CV**.
- Feature importance uses **permutation importance** (drop in ROC AUC when each feature is shuffled).

## Notes
If you are required to use RandomForest specifically, you can swap the estimator in `src/train.py` and keep the same preprocessing and importance workflow. Logistic Regression is included as a strong, explainable baseline.

