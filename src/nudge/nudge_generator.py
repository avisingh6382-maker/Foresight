"""
ForeSight — Feature 8: Intelligent Financial Nudge Engine

Combines outputs from existing validated ForeSight modules (expense classification,
monthly/weekly forecasting, monthly/weekly K-Means behaviour clustering, causal
Rolling MAD & Transaction Log MAD anomaly detection, active recurring-payment
detection, historical baselines, and payment-mode summaries) into explainable,
prioritised, deterministic financial nudges.

Primary entry point:
    generate_nudges(signals, as_of_date=None, user_preferences=None)
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# Resolve ForeSight project root dynamically so src.* imports work from any working directory
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(DEFAULT_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_PROJECT_ROOT))

from src.forecasting.monthly_forecasting import forecast_monthly_spending
from src.forecasting.weekly_forecasting import forecast_next_week, forecast_with_bundle
from src.recurring import recurring_detector as rd_mod

RAW_CSV_PATH = DEFAULT_PROJECT_ROOT / "data" / "raw" / "Daily Household Transactions.csv"

FINANCIAL_EXPENSE_CATEGORIES = {
    "Money transfer",
    "Investment",
    "Public Provident Fund",
    "Recurring Deposit",
}

FINANCIAL_EXPENSE_NOTES = {
    "public provident fund",
    "permanent residence money transfer",
}

P99_REFERENCE_INR = 5000.0
MIN_CATEGORY_MAD_SAMPLES = 20
LOG_MAD_Z_THRESHOLD = 3.5
WEEKLY_MAD_WINDOW = 8
WEEKLY_MAD_MIN_PERIODS = 4
WEEKLY_MAD_Z_THRESHOLD = 3.5

DEFAULT_NUDGE_PREFERENCES = {
    # Category 1: Recurring
    "upcoming_window_days": 14,
    "upcoming_large_window_days": 30,
    "large_recurring_inr": 5000.0,
    "overdue_grace_days": 30,
    # Category 2: Overspending & Forecasts
    "monthly_budget_inr": None,
    "min_days_for_monthly_pace": 7,
    "monthly_overspend_ratio": 1.20,
    "monthly_forecast_elevation_ratio": 1.25,
    "weekly_pace_alert_ratio": 1.35,
    "weekly_pace_min_delta_inr": 500.0,
    # Category 3: Unusual Spending
    "p99_reference_inr": 5000.0,
    "max_unusual_tx_nudges": 3,
    # Category 4: Behavioural & Category Saving
    "category_trend_increase_ratio": 1.25,
    "category_min_recent_avg_inr": 1000.0,
    "discretionary_share_threshold": 0.12,
    "suggested_trim_rate": 0.10,
    "min_monthly_saving_inr": 200.0,
    "max_category_saving_nudges": 2,
    # Category 5: Payment Mode & Commitments
    "cash_share_high_threshold": 0.25,
    "cash_share_jump_threshold": 0.05,
    "min_90d_tx_for_mode_nudge": 10,
    "mode_concentration_threshold": 0.60,
    "mode_concentration_min_inr": 3000.0,
}

DISCRETIONARY_CATEGORIES = {
    "Food",
    "Transportation",
    "Household",
    "Apparel",
    "Social Life",
    "Tourism",
    "Beauty",
    "Grooming",
    "Gift",
    "Culture",
    "Other",
}

PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}
EVIDENCE_ORDER = {"Strong": 0, "Moderate": 1, "Weak": 2}
VALID_EVIDENCE_LEVELS = {"Strong", "Moderate", "Weak"}

SCORING_DISCLAIMER = (
    "Priority (urgency + financial impact) and Evidence Strength (data support + statistical/model reliability) "
    "are strictly separate deterministic indicators. Heuristic ranking scores are NOT calibrated probabilities."
)


# ============================================================
# 1. VERIFIED DATE-SAFE TRANSACTION LOADER
# ============================================================
def load_verified_transactions(raw_csv_path: Path = RAW_CSV_PATH) -> tuple[pd.DataFrame, dict]:
    """
    Read raw ForeSight transactions (read-only), parse dates with dayfirst=True,
    remove exact duplicates, preserve honest missing-text placeholders, and tag
    each row into Household Consumption, Financial Commitment / Transfer, or Income.
    """
    raw_csv_path = Path(raw_csv_path)
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Raw transaction CSV not found: {raw_csv_path}")

    df = pd.read_csv(raw_csv_path)
    raw_row_count = len(df)

    dt_parsed = pd.to_datetime(df["Date"], format="mixed", dayfirst=True, errors="coerce")
    invalid_dates = int(dt_parsed.isna().sum())
    date_inversions = int((dt_parsed.dt.normalize().diff() > pd.Timedelta(0)).sum())

    df = df.copy()
    df["Tx_DateTime"] = dt_parsed
    df["Tx_Date"] = dt_parsed.dt.normalize()
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")

    exact_dups = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    df["Category_Clean"] = df["Category"].fillna("Unknown").astype(str).str.strip()
    df["Subcategory_Clean"] = df["Subcategory"].fillna("Unknown").astype(str).str.strip()
    df["Note_Clean"] = df["Note"].fillna("No Note").astype(str).str.strip()
    df["Mode_Clean"] = df["Mode"].fillna("Unknown").astype(str).str.strip()
    df["Type_Clean"] = df["Income/Expense"].fillna("Unknown").astype(str).str.strip()

    valid_mask = df["Tx_Date"].notna() & df["Amount"].notna() & (df["Amount"] > 0)
    dropped_invalid = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()

    is_income = df["Type_Clean"] == "Income"
    is_transfer_out = df["Type_Clean"] == "Transfer-Out"
    is_fin_expense = (
        (df["Type_Clean"] == "Expense")
        & (
            df["Category_Clean"].isin(FINANCIAL_EXPENSE_CATEGORIES)
            | df["Note_Clean"].str.lower().isin(FINANCIAL_EXPENSE_NOTES)
        )
    )

    df["Payment_Scope"] = np.select(
        [is_income, is_transfer_out | is_fin_expense],
        ["Income", "Financial Commitment / Transfer"],
        default="Household Consumption",
    )

    df = (
        df.sort_values(["Tx_DateTime", "Category_Clean", "Amount"], ascending=[True, True, True])
        .reset_index(drop=True)
    )
    df["Tx_ID"] = [f"TX_{i:05d}" for i in range(1, len(df) + 1)]

    audit = {
        "source_path": str(raw_csv_path),
        "raw_rows": raw_row_count,
        "exact_duplicates_removed": exact_dups,
        "invalid_dates_found": invalid_dates,
        "date_inversions_raw_order": date_inversions,
        "invalid_rows_dropped": dropped_invalid,
        "clean_rows": len(df),
        "min_date": str(df["Tx_Date"].min().date()),
        "max_date": str(df["Tx_Date"].max().date()),
    }
    return df, audit


# ============================================================
# 2. UNIFIED LEAK-FREE SIGNAL LOADER
# ============================================================
def _safe_load_joblib(path: Path, audit_warnings: list):
    """Load a joblib artifact read-only, capturing version warnings transparently."""
    if not path.exists():
        audit_warnings.append(f"Missing optional artifact: {path.name}")
        return None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            obj = joblib.load(path)
        except Exception as exc:
            audit_warnings.append(f"Failed to load {path.name}: {type(exc).__name__}: {exc}")
            return None
        for w in caught:
            audit_warnings.append(f"{path.name} warning ({w.category.__name__}): {w.message}")
            break
    return obj


def _derive_monthly_cluster_profiles(bundle: dict) -> dict:
    """Derive human-readable cluster descriptions directly from monthly K-Means centroids."""
    feats = bundle["feature_names"]
    centers = pd.DataFrame(
        bundle["scaler"].inverse_transform(bundle["model"].cluster_centers_),
        columns=feats,
    )
    centers_inr = centers.copy()
    for col in ["Total_Spending", "Transaction_Count", "Average_Transaction"]:
        if col in centers_inr.columns:
            centers_inr[col] = np.expm1(centers_inr[col])

    ordered_ids = centers_inr["Total_Spending"].sort_values().index.tolist()
    labels_by_rank = (
        ["Modest-Intensity Month", "High-Intensity Month"]
        if len(ordered_ids) == 2
        else [f"Intensity Tier {i + 1}" for i in range(len(ordered_ids))]
    )

    profiles = {}
    for rank, cid in enumerate(ordered_ids):
        row = centers_inr.loc[cid]
        profiles[int(cid)] = {
            "label": labels_by_rank[rank],
            "centroid_total_spending_inr": round(float(row["Total_Spending"]), 2),
            "centroid_tx_count": round(float(row["Transaction_Count"]), 1),
            "centroid_avg_tx_inr": round(float(row["Average_Transaction"]), 2),
            "centroid_weekend_ratio": round(float(row["Weekend_Ratio"]), 3),
        }
    return profiles


def _derive_weekly_cluster_profiles(bundle: dict) -> dict:
    """Derive human-readable cluster descriptions directly from weekly K-Means centroids."""
    feats = bundle["feature_names"]
    centers = pd.DataFrame(
        bundle["scaler"].inverse_transform(bundle["model"].cluster_centers_),
        columns=feats,
    )
    profiles = {}
    for cid in centers.index:
        row = centers.loc[cid].sort_values(ascending=False)
        top_cats = {k: round(float(v), 3) for k, v in row.head(3).items() if v > 0.01}
        dom_cat, dom_share = row.index[0], float(row.iloc[0])
        if dom_share >= 0.45:
            label = f"{dom_cat}-Dominated Week"
        else:
            label = "Balanced Routine Mix Week"
        profiles[int(cid)] = {
            "label": label,
            "dominant_category": dom_cat,
            "dominant_share": round(dom_share, 3),
            "top_category_shares": top_cats,
        }
    return profiles


def _compute_causal_unusual_spending(
    cons_df: pd.DataFrame,
    weekly_series_completed: pd.Series,
    as_of_ts: pd.Timestamp,
    recent_days: int = 30,
) -> dict:
    """
    Compute leak-free anomaly signals strictly using prior history <= as_of_ts:
      1. Weekly Rolling MAD (window=8, min_periods=4, z >= 3.5, strictly shifted past window).
      2. Transaction-level Category Log MAD (min_samples=20; global log-MAD fallback otherwise, z >= 3.5).
      3. P99 reference tag (Amount >= ₹5,000) recorded as context, never as an unconditional anomaly rule.
    """
    weekly_anomalies = []
    latest_completed_week_status = None
    if len(weekly_series_completed) >= WEEKLY_MAD_MIN_PERIODS + 1:
        w_df = pd.DataFrame({"Total_Spending": weekly_series_completed})
        past = w_df["Total_Spending"].shift(1)
        w_df["Hist_Median"] = past.rolling(WEEKLY_MAD_WINDOW, min_periods=WEEKLY_MAD_MIN_PERIODS).median()
        w_df["Hist_MAD"] = past.rolling(WEEKLY_MAD_WINDOW, min_periods=WEEKLY_MAD_MIN_PERIODS).apply(
            lambda x: float(np.median(np.abs(x - np.median(x)))), raw=True
        )
        valid_mad = w_df["Hist_MAD"].notna() & (w_df["Hist_MAD"] > 0)
        w_df["Rolling_MAD_Z"] = np.where(
            valid_mad,
            0.6745 * (w_df["Total_Spending"] - w_df["Hist_Median"]) / w_df["Hist_MAD"],
            np.nan,
        )
        w_df["Is_Unusual_Week"] = (w_df["Rolling_MAD_Z"] >= WEEKLY_MAD_Z_THRESHOLD) & (
            w_df["Total_Spending"] > w_df["Hist_Median"]
        )

        last_w = w_df.iloc[-1]
        latest_completed_week_status = {
            "week": str(w_df.index[-1]),
            "total_spending_inr": round(float(last_w["Total_Spending"]), 2),
            "hist_median_inr": round(float(last_w["Hist_Median"]), 2) if pd.notna(last_w["Hist_Median"]) else None,
            "hist_mad_inr": round(float(last_w["Hist_MAD"]), 2) if pd.notna(last_w["Hist_MAD"]) else None,
            "rolling_mad_z": round(float(last_w["Rolling_MAD_Z"]), 2) if pd.notna(last_w["Rolling_MAD_Z"]) else None,
            "is_unusual_week": bool(last_w["Is_Unusual_Week"]),
        }

        recent_week_cutoff = as_of_ts - pd.Timedelta(days=max(recent_days, 28))
        for wk_period, row in w_df[w_df["Is_Unusual_Week"]].iterrows():
            wk_end = wk_period.end_time.normalize()
            if wk_end >= recent_week_cutoff:
                weekly_anomalies.append({
                    "week": str(wk_period),
                    "week_end_date": str(wk_end.date()),
                    "total_spending_inr": round(float(row["Total_Spending"]), 2),
                    "hist_median_inr": round(float(row["Hist_Median"]), 2),
                    "rolling_mad_z": round(float(row["Rolling_MAD_Z"]), 2),
                })

    recent_start = as_of_ts - pd.Timedelta(days=recent_days - 1)
    recent_tx = cons_df[cons_df["Tx_Date"] >= recent_start].copy()

    tx_anomalies = []
    large_ref_non_anomalies = []

    for _, tx in recent_tx.iterrows():
        tx_date = tx["Tx_Date"]
        tx_cat = tx["Category_Clean"]
        amt = float(tx["Amount"])
        log_amt = float(np.log1p(amt))
        exceeds_p99_ref = amt >= P99_REFERENCE_INR

        prior_all = cons_df[
            (cons_df["Tx_Date"] < tx_date)
            | ((cons_df["Tx_Date"] == tx_date) & (cons_df["Tx_ID"] < tx["Tx_ID"]))
        ]
        prior_cat = prior_all[prior_all["Category_Clean"] == tx_cat]

        if len(prior_cat) >= MIN_CATEGORY_MAD_SAMPLES:
            ref_vals = np.log1p(prior_cat["Amount"].to_numpy(dtype=float))
            ref_raw = prior_cat["Amount"].to_numpy(dtype=float)
            baseline_scope = "category_log_mad"
        elif len(prior_all) >= MIN_CATEGORY_MAD_SAMPLES:
            ref_vals = np.log1p(prior_all["Amount"].to_numpy(dtype=float))
            ref_raw = prior_all["Amount"].to_numpy(dtype=float)
            baseline_scope = "global_log_mad_fallback"
        else:
            continue

        med_log = float(np.median(ref_vals))
        mad_log = float(np.median(np.abs(ref_vals - med_log)))
        med_inr = float(np.median(ref_raw))
        p95_inr = float(np.percentile(ref_raw, 95))

        if mad_log > 1e-6:
            log_mad_z = float(0.6745 * (log_amt - med_log) / mad_log)
        else:
            log_mad_z = float((amt / max(med_inr, 1.0)) * 2.0) if (amt >= 2.0 * med_inr and amt >= 500.0) else 0.0

        is_stat_anomaly = (log_mad_z >= LOG_MAD_Z_THRESHOLD) and (amt > med_inr)

        record = {
            "tx_id": tx["Tx_ID"],
            "date": str(tx_date.date()),
            "category": tx_cat,
            "subcategory": tx["Subcategory_Clean"],
            "note": tx["Note_Clean"],
            "mode": tx["Mode_Clean"],
            "amount_inr": round(amt, 2),
            "baseline_scope": baseline_scope,
            "prior_sample_count": int(len(ref_vals)),
            "baseline_median_inr": round(med_inr, 2),
            "baseline_p95_inr": round(p95_inr, 2),
            "log_mad_z": round(log_mad_z, 2),
            "exceeds_p99_reference": bool(exceeds_p99_ref),
            "is_statistical_anomaly": bool(is_stat_anomaly),
        }

        if is_stat_anomaly:
            tx_anomalies.append(record)
        elif exceeds_p99_ref:
            large_ref_non_anomalies.append(record)

    tx_anomalies = sorted(tx_anomalies, key=lambda r: (r["log_mad_z"], r["amount_inr"]), reverse=True)
    return {
        "thresholds": {
            "weekly_mad_window": WEEKLY_MAD_WINDOW,
            "weekly_mad_z": WEEKLY_MAD_Z_THRESHOLD,
            "tx_log_mad_z": LOG_MAD_Z_THRESHOLD,
            "min_category_samples": MIN_CATEGORY_MAD_SAMPLES,
            "p99_reference_inr": P99_REFERENCE_INR,
            "recent_lookback_days": recent_days,
        },
        "latest_completed_week": latest_completed_week_status,
        "recent_unusual_weeks": weekly_anomalies,
        "recent_unusual_transactions": tx_anomalies,
        "recent_large_reference_non_anomalies": large_ref_non_anomalies,
    }


def build_unified_signals(
    df_transactions: pd.DataFrame | None = None,
    as_of_date=None,
    project_root: Path = DEFAULT_PROJECT_ROOT,
    include_models: bool = True,
    precomputed_recurring: list[dict] | None = None,
    precomputed_classifications: pd.DataFrame | None = None,
    recent_anomaly_days: int = 30,
) -> dict:
    """
    Build a standardised, leak-free ForeSight signal dictionary as of `as_of_date`.
    Handles missing optional artifacts cleanly without modifying saved models or CSVs.
    """
    project_root = Path(project_root)
    models_dir = project_root / "models"
    audit_warnings = []
    signal_status = {}

    if df_transactions is None or len(df_transactions) == 0:
        as_of_ts = pd.to_datetime(as_of_date).normalize() if as_of_date is not None else pd.Timestamp.today().normalize()
        audit_warnings.append("Empty or missing transaction DataFrame provided.")
        return {
            "as_of_date": str(as_of_ts.date()),
            "signal_status": {k: "missing" for k in [
                "transactions", "expense_classification", "forecasts", "clustering",
                "unusual_spending", "recurring_payments", "historical_baselines", "payment_mode_summaries"
            ]},
            "audit": {"warnings": audit_warnings, "max_tx_date_used": None, "future_rows_excluded": 0},
            "expense_classification": None,
            "forecasts": None,
            "clustering": None,
            "unusual_spending": None,
            "recurring_payments": {"active": precomputed_recurring or [], "historical_count": 0} if precomputed_recurring else None,
            "historical_baselines": None,
            "payment_mode_summaries": None,
        }

    df = df_transactions.copy()
    if "Tx_Date" not in df.columns:
        df["Tx_Date"] = pd.to_datetime(df["Date"], format="mixed", dayfirst=True, errors="coerce").dt.normalize()
    else:
        df["Tx_Date"] = pd.to_datetime(df["Tx_Date"], errors="coerce").dt.normalize()
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df = df[df["Tx_Date"].notna() & df["Amount"].notna() & (df["Amount"] > 0)].copy()

    for raw_c, clean_c, default_val in [
        ("Category", "Category_Clean", "Unknown"),
        ("Subcategory", "Subcategory_Clean", "Unknown"),
        ("Note", "Note_Clean", "No Note"),
        ("Mode", "Mode_Clean", "Unknown"),
        ("Income/Expense", "Type_Clean", "Expense"),
    ]:
        if clean_c not in df.columns:
            src = df[raw_c] if raw_c in df.columns else pd.Series(default_val, index=df.index)
            df[clean_c] = src.fillna(default_val).astype(str).str.strip()

    if "Payment_Scope" not in df.columns:
        is_inc = df["Type_Clean"] == "Income"
        is_fin = (df["Type_Clean"] == "Transfer-Out") | (
            (df["Type_Clean"] == "Expense")
            & (
                df["Category_Clean"].isin(FINANCIAL_EXPENSE_CATEGORIES)
                | df["Note_Clean"].str.lower().isin(FINANCIAL_EXPENSE_NOTES)
            )
        )
        df["Payment_Scope"] = np.select([is_inc, is_fin], ["Income", "Financial Commitment / Transfer"], default="Household Consumption")

    if "Tx_ID" not in df.columns:
        df = df.sort_values("Tx_Date").reset_index(drop=True)
        df["Tx_ID"] = [f"TX_{i:05d}" for i in range(1, len(df) + 1)]

    as_of_ts = pd.to_datetime(as_of_date).normalize() if as_of_date is not None else df["Tx_Date"].max()
    total_before_cutoff = len(df)
    df = df[df["Tx_Date"] <= as_of_ts].copy()
    future_excluded = total_before_cutoff - len(df)

    if len(df) == 0:
        audit_warnings.append(f"No transactions found on or before {as_of_ts.date()}.")
        return {
            "as_of_date": str(as_of_ts.date()),
            "signal_status": {"transactions": "empty_after_cutoff"},
            "audit": {"warnings": audit_warnings, "max_tx_date_used": None, "future_rows_excluded": future_excluded},
            "expense_classification": None,
            "forecasts": None,
            "clustering": None,
            "unusual_spending": None,
            "recurring_payments": None,
            "historical_baselines": None,
            "payment_mode_summaries": None,
        }

    cons_df = df[df["Payment_Scope"] == "Household Consumption"].copy()
    fin_df = df[df["Payment_Scope"] == "Financial Commitment / Transfer"].copy()
    inc_df = df[df["Payment_Scope"] == "Income"].copy()
    outgoing_df = df[df["Payment_Scope"].isin(["Household Consumption", "Financial Commitment / Transfer"])].copy()
    signal_status["transactions"] = "loaded"

    # 1. Expense Classification Signal
    clf_signal = {"source": "verified_transaction_categories", "model_inference_available": False}
    meta_path = models_dir / "foresight_expense_classifier_metadata.json"
    if include_models and meta_path.exists():
        clf_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        clf_signal["model_metadata"] = {
            "model_name": clf_meta.get("model_name"),
            "version": clf_meta.get("version"),
            "accuracy": clf_meta.get("accuracy"),
            "weighted_f1": clf_meta.get("weighted_f1"),
            "macro_f1": clf_meta.get("macro_f1"),
            "supported_categories": clf_meta.get("categories", []),
        }
        clf_obj = _safe_load_joblib(models_dir / "foresight_expense_classifier.joblib", audit_warnings)
        if clf_obj is not None:
            try:
                smoke = pd.DataFrame([{"Note": "lunch", "Amount": 200.0, "Mode": "Cash", "DayOfWeek": 2, "Month": 9}])
                _ = clf_obj.predict(smoke)
                clf_signal["model_inference_available"] = True
                signal_status["expense_classification"] = "loaded"
            except Exception as exc:
                audit_warnings.append(
                    f"Expense classifier inference unavailable under current scikit-learn ({type(exc).__name__}: {exc}); "
                    "using verified transaction categories as fallback."
                )
                clf_signal["inference_error"] = f"{type(exc).__name__}: {exc}"
                signal_status["expense_classification"] = "fallback_verified_categories"
        else:
            signal_status["expense_classification"] = "fallback_verified_categories"
    else:
        signal_status["expense_classification"] = "fallback_verified_categories"

    if precomputed_classifications is not None and len(precomputed_classifications) > 0:
        clf_signal["precomputed_rows"] = int(len(precomputed_classifications))
        clf_signal["source"] = "precomputed_classifications"

    if len(cons_df) > 0:
        known_cats = set(clf_signal.get("model_metadata", {}).get("supported_categories", []))
        clf_signal["observed_category_counts"] = cons_df["Category_Clean"].value_counts().to_dict()
        clf_signal["unsupported_or_unseen_categories"] = (
            sorted(set(cons_df["Category_Clean"].unique()) - known_cats) if known_cats else []
        )

    # Helper Time Series (Monthly & Weekly Household Consumption)
    current_month_period = as_of_ts.to_period("M")
    month_is_complete = as_of_ts.day == as_of_ts.days_in_month
    days_elapsed_month = int(as_of_ts.day)
    days_in_current_month = int(as_of_ts.days_in_month)

    current_week_period = as_of_ts.to_period("W-SUN")
    week_is_complete = as_of_ts.weekday() == 6

    if len(cons_df) > 0:
        cons_df["Month_Period"] = cons_df["Tx_Date"].dt.to_period("M")
        cons_df["Week_Period"] = cons_df["Tx_Date"].dt.to_period("W-SUN")

        all_months = pd.period_range(cons_df["Month_Period"].min(), current_month_period, freq="M")
        monthly_spend_all = cons_df.groupby("Month_Period")["Amount"].sum().reindex(all_months, fill_value=0.0)
        monthly_spend_completed = (
            monthly_spend_all if month_is_complete else monthly_spend_all.iloc[:-1]
        )

        all_weeks = pd.period_range(cons_df["Week_Period"].min(), current_week_period, freq="W-SUN")
        weekly_spend_all = cons_df.groupby("Week_Period")["Amount"].sum().reindex(all_weeks, fill_value=0.0)
        weekly_spend_completed = (
            weekly_spend_all if week_is_complete else weekly_spend_all.iloc[:-1]
        )
    else:
        monthly_spend_all = pd.Series(dtype=float)
        monthly_spend_completed = pd.Series(dtype=float)
        weekly_spend_all = pd.Series(dtype=float)
        weekly_spend_completed = pd.Series(dtype=float)

    # 2. Monthly & Weekly Forecasts (Validated src/forecasting/)
    monthly_bundle = _safe_load_joblib(models_dir / "monthly_forecasting_bundle.joblib", audit_warnings) if include_models else None
    weekly_bundle = _safe_load_joblib(models_dir / "weekly_forecasting_bundle.joblib", audit_warnings) if include_models else None

    monthly_fc_info = {
        "method": "Naive (last completed month)",
        "current_month": str(current_month_period),
        "month_is_complete": bool(month_is_complete),
        "days_elapsed_in_month": days_elapsed_month,
        "days_in_month": days_in_current_month,
        "month_progress_ratio": round(days_elapsed_month / days_in_current_month, 4),
        "current_month_actual_inr": round(float(monthly_spend_all.get(current_month_period, 0.0)), 2),
        "projected_month_end_linear_inr": round(
            float(monthly_spend_all.get(current_month_period, 0.0)) * (days_in_current_month / max(days_elapsed_month, 1)), 2
        ),
        "forecast_for_target_month": None,
        "forecast_amount_inr": None,
        "reference_mae_inr": round(float(monthly_bundle["evaluation_metrics"]["MAE"]), 2) if monthly_bundle else None,
    }
    if len(monthly_spend_completed) >= 1:
        try:
            fc_df = forecast_monthly_spending(monthly_spend_completed, periods=1)
            monthly_fc_info["last_completed_month"] = str(monthly_spend_completed.index[-1])
            monthly_fc_info["last_completed_month_spend_inr"] = round(float(monthly_spend_completed.iloc[-1]), 2)
            monthly_fc_info["forecast_for_target_month"] = str(fc_df.index[0])
            monthly_fc_info["forecast_amount_inr"] = round(float(fc_df["Forecast_Spending"].iloc[0]), 2)
        except Exception as exc:
            audit_warnings.append(f"Monthly forecast failed: {exc}")

    weekly_fc_info = {
        "method": "7-Week Rolling Median",
        "window": int(weekly_bundle["primary_window"]) if weekly_bundle else 7,
        "current_week": str(current_week_period),
        "week_is_complete": bool(week_is_complete),
        "current_week_actual_inr": round(float(weekly_spend_all.get(current_week_period, 0.0)), 2),
        "last_completed_week": str(weekly_spend_completed.index[-1]) if len(weekly_spend_completed) >= 1 else None,
        "last_completed_week_spend_inr": round(float(weekly_spend_completed.iloc[-1]), 2) if len(weekly_spend_completed) >= 1 else None,
        "forecast_next_week_inr": None,
        "reference_test_mae_inr": round(float(weekly_bundle["final_test_metrics"]["rolling_median_7_MAE"]), 2) if weekly_bundle else None,
    }
    if len(weekly_spend_completed) >= weekly_fc_info["window"]:
        try:
            w_pred = (
                forecast_with_bundle(weekly_spend_completed, weekly_bundle)
                if weekly_bundle is not None
                else forecast_next_week(weekly_spend_completed, window=7)
            )
            weekly_fc_info["forecast_next_week_inr"] = round(float(w_pred), 2)
        except Exception as exc:
            audit_warnings.append(f"Weekly forecast failed: {exc}")

    forecasts_signal = {"monthly": monthly_fc_info, "weekly": weekly_fc_info}
    signal_status["forecasts"] = (
        "computed" if (monthly_fc_info["forecast_amount_inr"] is not None or weekly_fc_info["forecast_next_week_inr"] is not None)
        else "insufficient_history"
    )

    # 3. Weekly & Monthly K-Means Behaviour Clusters
    clustering_signal = {"monthly": None, "weekly": None}
    if include_models and len(cons_df) > 0:
        m_bundle = _safe_load_joblib(models_dir / "monthly_clustering_bundle.joblib", audit_warnings)
        if m_bundle is not None and len(monthly_spend_completed) >= 1:
            target_m = monthly_spend_completed.index[-1]
            m_sub = cons_df[cons_df["Month_Period"] == target_m]
            m_total = float(m_sub["Amount"].sum())
            m_count = int(len(m_sub))
            m_avg = float(m_total / m_count) if m_count > 0 else 0.0
            m_wknd = float(m_sub["Tx_Date"].dt.day_of_week.isin([5, 6]).mean()) if m_count > 0 else 0.0

            x_m = pd.DataFrame([{
                "Total_Spending": np.log1p(m_total),
                "Transaction_Count": np.log1p(m_count),
                "Average_Transaction": np.log1p(m_avg),
                "Weekend_Ratio": m_wknd,
            }])[m_bundle["feature_names"]]

            m_cid = int(m_bundle["model"].predict(m_bundle["scaler"].transform(x_m))[0])
            m_profiles = _derive_monthly_cluster_profiles(m_bundle)
            clustering_signal["monthly"] = {
                "evaluated_month": str(target_m),
                "cluster_id": m_cid,
                "cluster_label": m_profiles[m_cid]["label"],
                "observed_features": {
                    "total_spending_inr": round(m_total, 2),
                    "tx_count": m_count,
                    "avg_tx_inr": round(m_avg, 2),
                    "weekend_ratio": round(m_wknd, 3),
                },
                "all_cluster_profiles": m_profiles,
                "test_silhouette": m_bundle.get("metadata", {}).get("test_silhouette"),
            }

        w_bundle = _safe_load_joblib(models_dir / "weekly_clustering_bundle.joblib", audit_warnings)
        if w_bundle is not None and len(weekly_spend_completed) >= 1:
            w_feats = w_bundle["feature_names"]
            w_profiles = _derive_weekly_cluster_profiles(w_bundle)
            recent_wks = weekly_spend_completed.index[-4:]
            recent_assignments = []
            for wk in recent_wks:
                w_sub = cons_df[cons_df["Week_Period"] == wk]
                w_tot = float(w_sub["Amount"].sum())
                cat_sums = w_sub.groupby("Category_Clean")["Amount"].sum()
                shares = {c: (float(cat_sums.get(c, 0.0)) / w_tot if w_tot > 0 else 0.0) for c in w_feats}
                x_w = pd.DataFrame([shares])[w_feats]
                w_cid = int(w_bundle["model"].predict(w_bundle["scaler"].transform(x_w))[0])
                recent_assignments.append({
                    "week": str(wk),
                    "total_spending_inr": round(w_tot, 2),
                    "cluster_id": w_cid,
                    "cluster_label": w_profiles[w_cid]["label"],
                })
            clustering_signal["weekly"] = {
                "latest_completed_week": recent_assignments[-1],
                "recent_4_weeks": recent_assignments,
                "all_cluster_profiles": w_profiles,
                "test_silhouette": w_bundle.get("metadata", {}).get("test_silhouette"),
            }

    signal_status["clustering"] = (
        "computed" if (clustering_signal["monthly"] or clustering_signal["weekly"]) else "unavailable"
    )

    # 4. Unusual Spending Detection (Causal MAD + Log MAD)
    unusual_signal = _compute_causal_unusual_spending(
        cons_df=cons_df,
        weekly_series_completed=weekly_spend_completed,
        as_of_ts=as_of_ts,
        recent_days=recent_anomaly_days,
    )
    signal_status["unusual_spending"] = "computed" if len(cons_df) >= MIN_CATEGORY_MAD_SAMPLES else "insufficient_history"

    # 5. Recurring Payment Schedule (Causal at as_of_date)
    if precomputed_recurring is not None:
        active_list = []
        for rec in precomputed_recurring:
            r_copy = dict(rec)
            last_dt = pd.to_datetime(r_copy.get("Last_Payment_Date"), errors="coerce")
            if pd.notna(last_dt) and last_dt.normalize() > as_of_ts:
                continue
            next_dt = pd.to_datetime(r_copy.get("Expected_Next_Date"), errors="coerce")
            if pd.notna(next_dt):
                r_copy["Days_Until_Next"] = int((next_dt.normalize() - as_of_ts).days)
            active_list.append(r_copy)
        recurring_signal = {
            "source": "precomputed",
            "active": active_list,
            "active_count": len(active_list),
            "historical_count": None,
            "active_monthly_equivalent_by_scope": {},
        }
        signal_status["recurring_payments"] = "precomputed"
    elif len(outgoing_df) > 0:
        rec_all = rd_mod.detect_recurring_payments(outgoing_df, as_of_date=as_of_ts)
        rec_det = rec_all[rec_all["Is_Recurring"]].copy()
        if len(rec_det) > 0:
            rec_det["Monthly_Equivalent_INR"] = (
                rec_det["Expected_Next_Amount"] * rec_det["Detected_Frequency"].map(rd_mod.MONTHLY_MULTIPLIER)
            ).round(2)
            rec_det["Days_Until_Next"] = (rec_det["Expected_Next_Date"] - as_of_ts).dt.days

        active_df = rec_det[rec_det["Status"] == "Active"].sort_values("Expected_Next_Date").copy()
        hist_df = rec_det[rec_det["Status"] != "Active"].copy()

        active_records = []
        for _, r in active_df.iterrows():
            active_records.append({
                "Merchant_Key": r["Merchant_Key"],
                "Merchant_Name": r["Merchant_Name"],
                "Payment_Scope": r["Payment_Scope"],
                "Category": r["Category"],
                "Subcategory": r["Subcategory"],
                "Primary_Mode": r["Primary_Mode"],
                "Detected_Frequency": r["Detected_Frequency"],
                "Unique_Date_Count": int(r["Unique_Date_Count"]),
                "Last_Payment_Date": str(pd.Timestamp(r["Last_Payment_Date"]).date()),
                "Expected_Next_Date": str(pd.Timestamp(r["Expected_Next_Date"]).date()) if pd.notna(r["Expected_Next_Date"]) else None,
                "Days_Until_Next": int(r["Days_Until_Next"]) if pd.notna(r["Days_Until_Next"]) else None,
                "Expected_Next_Amount": round(float(r["Expected_Next_Amount"]), 2),
                "Monthly_Equivalent_INR": round(float(r["Monthly_Equivalent_INR"]), 2),
                "Evidence_Score": round(float(r["Evidence_Score"]), 1),
                "Evidence_Label": r["Evidence_Label"],
                "Status": r["Status"],
                "Price_Change_Detected": bool(r["Price_Change_Detected"]),
                "Explanation": r["Explanation"],
            })

        scope_equiv = (
            active_df.groupby("Payment_Scope")["Monthly_Equivalent_INR"].sum().round(2).to_dict()
            if len(active_df) > 0 else {}
        )
        recurring_signal = {
            "source": "src.recurring.recurring_detector",
            "active": active_records,
            "active_count": len(active_records),
            "historical_count": int(len(hist_df)),
            "total_active_monthly_equivalent_inr": round(float(active_df["Monthly_Equivalent_INR"].sum()), 2) if len(active_df) > 0 else 0.0,
            "active_monthly_equivalent_by_scope": scope_equiv,
        }
        signal_status["recurring_payments"] = "computed"
    else:
        recurring_signal = None
        signal_status["recurring_payments"] = "missing"

    # 6. Historical Monthly & Category Baselines (Consumption Only)
    if len(cons_df) > 0:
        m_vals = monthly_spend_completed.to_numpy(dtype=float) if len(monthly_spend_completed) > 0 else monthly_spend_all.to_numpy(dtype=float)
        cat_baselines = {}
        completed_cons = cons_df[cons_df["Month_Period"].isin(monthly_spend_completed.index)]
        current_month_cons = cons_df[cons_df["Month_Period"] == current_month_period]
        total_cons_inr = float(cons_df["Amount"].sum())

        if len(monthly_spend_completed) > 0:
            cat_pivot = (
                completed_cons.pivot_table(
                    index="Month_Period", columns="Category_Clean", values="Amount", aggfunc="sum", fill_value=0.0
                )
                .reindex(monthly_spend_completed.index, fill_value=0.0)
            )
            recent_3m_idx = monthly_spend_completed.index[-3:]
            prior_idx = monthly_spend_completed.index[:-3]

            for cat in cons_df["Category_Clean"].unique():
                series_c = cat_pivot[cat] if cat in cat_pivot.columns else pd.Series(0.0, index=monthly_spend_completed.index)
                active_months = series_c[series_c > 0]
                mtd_amt = float(current_month_cons.loc[current_month_cons["Category_Clean"] == cat, "Amount"].sum())
                recent_3m_mean = float(series_c.loc[recent_3m_idx].mean()) if len(recent_3m_idx) > 0 else 0.0
                prior_mean = float(series_c.loc[prior_idx].mean()) if len(prior_idx) >= 3 else float(series_c.mean())

                cat_baselines[cat] = {
                    "total_spend_inr": round(float(cons_df.loc[cons_df["Category_Clean"] == cat, "Amount"].sum()), 2),
                    "share_of_consumption": round(float(cons_df.loc[cons_df["Category_Clean"] == cat, "Amount"].sum()) / max(total_cons_inr, 1e-9), 4),
                    "tx_count": int((cons_df["Category_Clean"] == cat).sum()),
                    "monthly_median_all_months_inr": round(float(series_c.median()), 2),
                    "monthly_mean_all_months_inr": round(float(series_c.mean()), 2),
                    "monthly_median_active_months_inr": round(float(active_months.median()), 2) if len(active_months) > 0 else 0.0,
                    "active_month_rate": round(float((series_c > 0).mean()), 3),
                    "recent_3m_avg_inr": round(recent_3m_mean, 2),
                    "prior_avg_inr": round(prior_mean, 2),
                    "current_month_mtd_inr": round(mtd_amt, 2),
                }

        baselines_signal = {
            "scope": "Household Consumption",
            "completed_month_count": int(len(monthly_spend_completed)),
            "monthly_median_inr": round(float(np.median(m_vals)), 2),
            "monthly_mean_inr": round(float(np.mean(m_vals)), 2),
            "monthly_p75_inr": round(float(np.percentile(m_vals, 75)), 2),
            "monthly_p90_inr": round(float(np.percentile(m_vals, 90)), 2),
            "monthly_iqr_inr": round(float(np.percentile(m_vals, 75) - np.percentile(m_vals, 25)), 2),
            "tx_p95_inr": round(float(cons_df["Amount"].quantile(0.95)), 2),
            "tx_p99_inr": round(float(cons_df["Amount"].quantile(0.99)), 2),
            "p99_reference_inr": P99_REFERENCE_INR,
            "categories": cat_baselines,
        }
        signal_status["historical_baselines"] = "computed"
    else:
        baselines_signal = None
        signal_status["historical_baselines"] = "missing"

    # 7. Payment-Mode & Financial Commitment Summaries (Separated by Scope)
    def _summarize_modes(sub: pd.DataFrame) -> dict:
        if len(sub) == 0:
            return {"total_tx": 0, "total_inr": 0.0, "cash_share_inr": 0.0, "digital_share_inr": 0.0, "by_mode": {}}
        tot = float(sub["Amount"].sum())
        grp = sub.groupby("Mode_Clean")["Amount"].agg(["count", "sum"]).sort_values("sum", ascending=False)
        by_mode = {
            m: {"tx_count": int(r["count"]), "total_inr": round(float(r["sum"]), 2), "share_inr": round(float(r["sum"]) / max(tot, 1e-9), 4)}
            for m, r in grp.iterrows()
        }
        cash_inr = float(sub.loc[sub["Mode_Clean"].str.lower() == "cash", "Amount"].sum())
        return {
            "total_tx": int(len(sub)),
            "total_inr": round(tot, 2),
            "cash_share_inr": round(cash_inr / max(tot, 1e-9), 4),
            "digital_share_inr": round((tot - cash_inr) / max(tot, 1e-9), 4),
            "by_mode": by_mode,
        }

    cons_total_inr = float(cons_df["Amount"].sum())
    fin_total_inr = float(fin_df["Amount"].sum())
    inc_total_inr = float(inc_df["Amount"].sum())

    recent_90_start = as_of_ts - pd.Timedelta(days=89)
    cons_90 = cons_df[cons_df["Tx_Date"] >= recent_90_start]
    fin_90 = fin_df[fin_df["Tx_Date"] >= recent_90_start]

    payment_mode_signal = {
        "household_consumption_all_time": _summarize_modes(cons_df),
        "household_consumption_last_90d": _summarize_modes(cons_90),
        "financial_commitments_all_time": _summarize_modes(fin_df),
        "financial_commitments_last_90d": _summarize_modes(fin_90),
        "scope_totals_to_date": {
            "household_consumption_inr": round(cons_total_inr, 2),
            "financial_commitments_inr": round(fin_total_inr, 2),
            "income_inr": round(inc_total_inr, 2),
            "commitment_to_total_outflow_ratio": round(fin_total_inr / max(cons_total_inr + fin_total_inr, 1e-9), 4),
            "commitment_to_income_ratio": round(fin_total_inr / inc_total_inr, 4) if inc_total_inr > 0 else None,
        },
    }
    signal_status["payment_mode_summaries"] = "computed"

    return {
        "as_of_date": str(as_of_ts.date()),
        "signal_status": signal_status,
        "audit": {
            "rows_used_total": int(len(df)),
            "rows_used_consumption": int(len(cons_df)),
            "rows_used_commitments": int(len(fin_df)),
            "rows_used_income": int(len(inc_df)),
            "future_rows_excluded": int(future_excluded),
            "max_tx_date_used": str(df["Tx_Date"].max().date()),
            "warnings": audit_warnings,
        },
        "expense_classification": clf_signal,
        "forecasts": forecasts_signal,
        "clustering": clustering_signal,
        "unusual_spending": unusual_signal,
        "recurring_payments": recurring_signal,
        "historical_baselines": baselines_signal,
        "payment_mode_summaries": payment_mode_signal,
    }


# ============================================================
# 3. RULE-BASED & STATISTICAL CANDIDATE NUDGE GENERATORS
# ============================================================
def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _parse_date_safe(val: Any) -> pd.Timestamp | None:
    if val is None:
        return None
    ts = pd.to_datetime(val, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.normalize()


def _fmt_inr(val: float) -> str:
    return f"₹{val:,.2f}" if abs(val) < 1000 else f"₹{val:,.0f}"


def _merge_preferences(user_preferences: dict | None) -> dict:
    prefs = dict(DEFAULT_NUDGE_PREFERENCES)
    if isinstance(user_preferences, dict):
        for k, v in user_preferences.items():
            if k in prefs and v is not None:
                prefs[k] = v
    return prefs


def _gen_upcoming_recurring_nudges(
    signals: dict,
    as_of_ts: pd.Timestamp,
    prefs: dict,
    diagnostics: dict,
) -> list[dict]:
    rec_block = signals.get("recurring_payments")
    if not isinstance(rec_block, dict):
        return []

    active_items = rec_block.get("active") or []
    candidates = []
    std_win = int(prefs["upcoming_window_days"])
    large_win = int(prefs["upcoming_large_window_days"])
    large_amt = float(prefs["large_recurring_inr"])
    overdue_grace = int(prefs["overdue_grace_days"])

    for item in active_items:
        if not isinstance(item, dict):
            continue
        status = str(item.get("Status", "Active")).strip()
        if status.lower() != "active":
            diagnostics["skipped_historical_recurring"] += 1
            continue

        last_dt = _parse_date_safe(item.get("Last_Payment_Date"))
        if last_dt is not None and last_dt > as_of_ts:
            diagnostics["skipped_future_leakage_items"] += 1
            continue

        next_dt = _parse_date_safe(item.get("Expected_Next_Date"))
        amt = _safe_float(item.get("Expected_Next_Amount"))
        if next_dt is None or amt is None or amt <= 0:
            diagnostics["skipped_invalid_records"] += 1
            continue

        days_until = int((next_dt - as_of_ts).days)
        merchant_key = str(item.get("Merchant_Key") or item.get("Merchant_Name") or "unknown")
        merchant_name = str(item.get("Merchant_Name") or merchant_key)
        scope = str(item.get("Payment_Scope") or "Unknown")
        freq = str(item.get("Detected_Frequency") or "Recurring")
        ev_score = _safe_float(item.get("Evidence_Score"), 0.0)
        ev_label = str(item.get("Evidence_Label") or "Moderate")
        cycles = int(item.get("Unique_Date_Count") or 0)
        price_chg = bool(item.get("Price_Change_Detected", False))

        trigger_kind = None
        if -overdue_grace <= days_until < 0:
            trigger_kind = "overdue_recurring"
        elif 0 <= days_until <= std_win:
            trigger_kind = "due_soon_recurring"
        elif std_win < days_until <= large_win and amt >= large_amt:
            trigger_kind = "upcoming_large_recurring"

        if trigger_kind is None:
            continue

        scope_tag = "financial commitment" if "Financial" in scope else "household bill"
        if trigger_kind == "overdue_recurring":
            title = f"Expected {merchant_name} payment is {abs(days_until)} day(s) past usual cycle"
            msg = (
                f"Estimated {freq.lower()} {scope_tag} for {merchant_name} ({_fmt_inr(amt)}) was expected around "
                f"{next_dt.date()} ({abs(days_until)} day(s) ago, based on {cycles} prior cycles). "
                f"Verify whether it has already cleared or been paused."
            )
            urgency_hint = "high" if abs(days_until) <= 7 or amt >= large_amt else "medium"
        elif days_until <= 3:
            title = f"Upcoming {merchant_name} ({_fmt_inr(amt)}) due in {days_until} day(s)"
            msg = (
                f"Estimated {freq.lower()} {scope_tag} of {_fmt_inr(amt)} for {merchant_name} is expected on "
                f"{next_dt.date()} (in {days_until} day(s)). Keep funds ready in {item.get('Primary_Mode', 'your payment account')}."
            )
            urgency_hint = "high"
        elif trigger_kind == "due_soon_recurring":
            title = f"Upcoming {merchant_name} ({_fmt_inr(amt)}) expected in {days_until} days"
            msg = (
                f"Estimated {freq.lower()} {scope_tag} of {_fmt_inr(amt)} for {merchant_name} is expected around "
                f"{next_dt.date()} (in {days_until} days, last paid {last_dt.date() if last_dt is not None else 'N/A'})."
            )
            urgency_hint = "high" if (days_until <= 7 and amt >= large_amt) else "medium"
        else:
            title = f"Large recurring {scope_tag}: {merchant_name} ({_fmt_inr(amt)}) in {days_until} days"
            msg = (
                f"Plan ahead for your estimated {freq.lower()} {scope_tag} of {_fmt_inr(amt)} to {merchant_name} "
                f"expected around {next_dt.date()} (in {days_until} days)."
            )
            urgency_hint = "low"

        if price_chg:
            msg += " Note: a recent amount step-change was detected in prior cycles."

        candidates.append({
            "dedup_key": f"recurring::{merchant_key.lower()}::{next_dt.date()}",
            "nudge_category": "upcoming_recurring_payment",
            "sub_rule": trigger_kind,
            "scope": scope,
            "title": title,
            "message": msg,
            "trigger_source": "recurring_payments.active",
            "supporting_values": {
                "merchant_key": merchant_key,
                "merchant_name": merchant_name,
                "payment_scope": scope,
                "detected_frequency": freq,
                "expected_next_date": str(next_dt.date()),
                "days_until_next": days_until,
                "expected_next_amount_inr": round(amt, 2),
                "primary_mode": item.get("Primary_Mode"),
                "observed_cycles": cycles,
                "recurring_evidence_score": ev_score,
                "recurring_evidence_label": ev_label,
                "price_change_detected": price_chg,
                "is_estimated_not_confirmed": True,
            },
            "urgency_hint": urgency_hint,
            "evidence_basis": {
                "signal_type": "recurring_heuristic_score",
                "recurring_evidence_label": ev_label,
                "recurring_evidence_score": ev_score,
                "observed_cycles": cycles,
            },
            "generation_date": str(as_of_ts.date()),
        })

    return candidates


def _gen_monthly_overspend_forecast_nudges(
    signals: dict,
    as_of_ts: pd.Timestamp,
    prefs: dict,
    diagnostics: dict,
) -> list[dict]:
    fc = signals.get("forecasts")
    base = signals.get("historical_baselines")
    if not isinstance(fc, dict):
        return []

    candidates = []
    m_fc = fc.get("monthly") or {}
    w_fc = fc.get("weekly") or {}

    cur_month = m_fc.get("current_month")
    cur_mtd = _safe_float(m_fc.get("current_month_actual_inr"))
    proj_eom = _safe_float(m_fc.get("projected_month_end_linear_inr"))
    days_elapsed = int(m_fc.get("days_elapsed_in_month") or 0)
    days_in_month = int(m_fc.get("days_in_month") or 30)
    month_complete = bool(m_fc.get("month_is_complete", False))
    fc_amt = _safe_float(m_fc.get("forecast_amount_inr"))
    fc_target = m_fc.get("forecast_for_target_month")
    last_comp_month = m_fc.get("last_completed_month")
    fc_mae = _safe_float(m_fc.get("reference_mae_inr"))

    med_m = _safe_float(base.get("monthly_median_inr")) if isinstance(base, dict) else None
    p75_m = _safe_float(base.get("monthly_p75_inr")) if isinstance(base, dict) else None
    comp_months = int(base.get("completed_month_count") or 0) if isinstance(base, dict) else 0
    user_budget = _safe_float(prefs.get("monthly_budget_inr"))

    ceiling = user_budget if (user_budget is not None and user_budget > 0) else p75_m
    ceiling_label = "your monthly budget" if (user_budget is not None and user_budget > 0) else "your 75th-percentile historical monthly spend"
    baseline_ref = user_budget if (user_budget is not None and user_budget > 0) else med_m

    if cur_mtd is not None and ceiling is not None and ceiling > 0:
        if cur_mtd > ceiling:
            over_inr = cur_mtd - ceiling
            over_pct = (over_inr / ceiling) * 100.0
            candidates.append({
                "dedup_key": f"monthly_overspend::actual::{cur_month}",
                "nudge_category": "monthly_overspending_and_forecast",
                "sub_rule": "current_month_exceeded_ceiling",
                "scope": "Household Consumption",
                "title": f"{cur_month} household consumption ({_fmt_inr(cur_mtd)}) exceeded reference ceiling",
                "message": (
                    f"Household consumption in {cur_month} has reached {_fmt_inr(cur_mtd)} "
                    f"({over_pct:.1f}% above {ceiling_label} of {_fmt_inr(ceiling)}; "
                    f"excludes investments and transfers). Review discretionary categories for the remainder of the month."
                ),
                "trigger_source": "forecasts.monthly + historical_baselines",
                "supporting_values": {
                    "month": cur_month,
                    "current_month_actual_inr": round(cur_mtd, 2),
                    "reference_ceiling_inr": round(ceiling, 2),
                    "reference_ceiling_type": "user_budget" if user_budget else "historical_p75",
                    "historical_monthly_median_inr": med_m,
                    "over_ceiling_inr": round(over_inr, 2),
                    "over_ceiling_pct": round(over_pct, 1),
                    "days_elapsed_in_month": days_elapsed,
                    "completed_month_count": comp_months,
                },
                "urgency_hint": "high",
                "evidence_basis": {
                    "signal_type": "actual_consumption_vs_baseline",
                    "completed_month_count": comp_months,
                    "uses_user_budget": bool(user_budget),
                },
                "generation_date": str(as_of_ts.date()),
            })
        elif (
            not month_complete
            and days_elapsed >= int(prefs["min_days_for_monthly_pace"])
            and proj_eom is not None
            and baseline_ref is not None
            and baseline_ref > 0
            and proj_eom >= float(prefs["monthly_overspend_ratio"]) * baseline_ref
            and proj_eom > ceiling
        ):
            pct_above = ((proj_eom - baseline_ref) / baseline_ref) * 100.0
            candidates.append({
                "dedup_key": f"monthly_overspend::pace::{cur_month}",
                "nudge_category": "monthly_overspending_and_forecast",
                "sub_rule": "current_month_pace_alert",
                "scope": "Household Consumption",
                "title": f"{cur_month} spending pace projects {_fmt_inr(proj_eom)} by month-end",
                "message": (
                    f"Through day {days_elapsed}/{days_in_month}, household consumption is {_fmt_inr(cur_mtd)}. "
                    f"At this linear pace, month-end spending would reach {_fmt_inr(proj_eom)} "
                    f"({pct_above:.1f}% above your {_fmt_inr(baseline_ref)} baseline)."
                ),
                "trigger_source": "forecasts.monthly + historical_baselines",
                "supporting_values": {
                    "month": cur_month,
                    "current_month_actual_inr": round(cur_mtd, 2),
                    "projected_month_end_linear_inr": round(proj_eom, 2),
                    "reference_baseline_inr": round(baseline_ref, 2),
                    "reference_ceiling_inr": round(ceiling, 2),
                    "days_elapsed_in_month": days_elapsed,
                    "days_in_month": days_in_month,
                    "completed_month_count": comp_months,
                },
                "urgency_hint": "medium",
                "evidence_basis": {
                    "signal_type": "linear_month_pace_projection",
                    "days_elapsed_in_month": days_elapsed,
                    "completed_month_count": comp_months,
                },
                "generation_date": str(as_of_ts.date()),
            })

    if (
        fc_amt is not None
        and med_m is not None
        and med_m > 0
        and fc_amt >= float(prefs["monthly_forecast_elevation_ratio"]) * med_m
    ):
        pct_above_med = ((fc_amt - med_m) / med_m) * 100.0
        pace_note = ""
        if not month_complete and cur_mtd is not None and proj_eom is not None and days_elapsed >= 7:
            if proj_eom < med_m:
                pace_note = (
                    f" However, actual {cur_month} consumption through day {days_elapsed} is {_fmt_inr(cur_mtd)} "
                    f"(linear pace {_fmt_inr(proj_eom)}), currently tracking below last month's elevated level."
                )
            else:
                pace_note = (
                    f" Current {cur_month} spending ({_fmt_inr(cur_mtd)} by day {days_elapsed}) is also trending high."
                )
        mae_note = f" (Naive baseline historical MAE: {_fmt_inr(fc_mae)}.)" if fc_mae is not None else ""
        candidates.append({
            "dedup_key": f"monthly_forecast::elevated::{fc_target}",
            "nudge_category": "monthly_overspending_and_forecast",
            "sub_rule": "elevated_naive_monthly_forecast",
            "scope": "Household Consumption",
            "title": f"Elevated {fc_target} consumption baseline: {_fmt_inr(fc_amt)} Naive forecast",
            "message": (
                f"Because {last_comp_month} household consumption reached {_fmt_inr(fc_amt)} "
                f"({pct_above_med:.1f}% above the {comp_months}-month median of {_fmt_inr(med_m)}), "
                f"the Naive baseline forecasts {_fmt_inr(fc_amt)} for {fc_target}.{pace_note}{mae_note}"
            ),
            "trigger_source": "forecasts.monthly (Naive) + historical_baselines",
            "supporting_values": {
                "forecast_for_target_month": fc_target,
                "forecast_amount_inr": round(fc_amt, 2),
                "last_completed_month": last_comp_month,
                "historical_monthly_median_inr": round(med_m, 2),
                "pct_above_median": round(pct_above_med, 1),
                "current_month_actual_inr": cur_mtd,
                "projected_month_end_linear_inr": proj_eom,
                "naive_reference_mae_inr": fc_mae,
                "completed_month_count": comp_months,
            },
            "urgency_hint": "medium" if (proj_eom is None or proj_eom >= med_m) else "low",
            "evidence_basis": {
                "signal_type": "naive_monthly_forecast_baseline",
                "completed_month_count": comp_months,
                "naive_mae_high": bool(fc_mae is not None and fc_mae >= med_m * 0.5),
            },
            "generation_date": str(as_of_ts.date()),
        })

    w_actual = _safe_float(w_fc.get("current_week_actual_inr"))
    w_pred = _safe_float(w_fc.get("forecast_next_week_inr"))
    cur_week = w_fc.get("current_week")
    if (
        w_actual is not None
        and w_pred is not None
        and w_pred > 0
        and w_actual >= float(prefs["weekly_pace_alert_ratio"]) * w_pred
        and (w_actual - w_pred) >= float(prefs["weekly_pace_min_delta_inr"])
    ):
        pct_over_w = ((w_actual - w_pred) / w_pred) * 100.0
        candidates.append({
            "dedup_key": f"weekly_pace::{cur_week}",
            "nudge_category": "monthly_overspending_and_forecast",
            "sub_rule": "weekly_spend_above_rolling_median",
            "scope": "Household Consumption",
            "title": f"This week's spending ({_fmt_inr(w_actual)}) is {pct_over_w:.0f}% above 7-week forecast",
            "message": (
                f"Household consumption in week {cur_week} has reached {_fmt_inr(w_actual)}, exceeding your "
                f"7-week rolling-median benchmark of {_fmt_inr(w_pred)} by {_fmt_inr(w_actual - w_pred)}."
            ),
            "trigger_source": "forecasts.weekly (7-Week Rolling Median)",
            "supporting_values": {
                "current_week": cur_week,
                "current_week_actual_inr": round(w_actual, 2),
                "weekly_forecast_benchmark_inr": round(w_pred, 2),
                "delta_inr": round(w_actual - w_pred, 2),
                "pct_above_benchmark": round(pct_over_w, 1),
                "reference_test_mae_inr": _safe_float(w_fc.get("reference_test_mae_inr")),
            },
            "urgency_hint": "medium",
            "evidence_basis": {
                "signal_type": "weekly_rolling_median_comparison",
                "rolling_window_weeks": int(w_fc.get("window") or 7),
            },
            "generation_date": str(as_of_ts.date()),
        })

    return candidates


def _gen_unusual_spending_nudges(
    signals: dict,
    as_of_ts: pd.Timestamp,
    prefs: dict,
    diagnostics: dict,
) -> list[dict]:
    unusual = signals.get("unusual_spending")
    if not isinstance(unusual, dict):
        return []

    candidates = []
    p99_ref = float(prefs["p99_reference_inr"])
    max_tx = int(prefs["max_unusual_tx_nudges"])

    non_anom_large = unusual.get("recent_large_reference_non_anomalies") or []
    diagnostics["p99_reference_not_flagged_as_anomaly"] = [
        {
            "tx_id": r.get("tx_id"),
            "date": r.get("date"),
            "category": r.get("category"),
            "amount_inr": r.get("amount_inr"),
            "log_mad_z": r.get("log_mad_z"),
            "reason": "Exceeds ₹5,000 P99 reference but below statistical Log-MAD threshold (z < 3.5).",
        }
        for r in non_anom_large
        if isinstance(r, dict)
    ]

    tx_anoms = unusual.get("recent_unusual_transactions") or []
    for rec in tx_anoms[:max_tx]:
        if not isinstance(rec, dict):
            continue
        tx_dt = _parse_date_safe(rec.get("date"))
        amt = _safe_float(rec.get("amount_inr"))
        z_val = _safe_float(rec.get("log_mad_z"))
        med_val = _safe_float(rec.get("baseline_median_inr"))
        if tx_dt is None or amt is None or amt <= 0 or z_val is None:
            diagnostics["skipped_invalid_records"] += 1
            continue
        if tx_dt > as_of_ts:
            diagnostics["skipped_future_leakage_items"] += 1
            continue

        cat = str(rec.get("category") or "Unknown")
        note = str(rec.get("note") or "No Note")
        subcat = str(rec.get("subcategory") or "Unknown")
        exceeds_p99 = bool(rec.get("exceeds_p99_reference", amt >= p99_ref))
        scope_label = (
            f"prior {cat} transactions"
            if rec.get("baseline_scope") == "category_log_mad"
            else "prior household consumption transactions (global fallback)"
        )
        p99_text = (
            f" It also exceeds the {_fmt_inr(p99_ref)} 99th-percentile household reference threshold."
            if exceeds_p99
            else f" Although below the {_fmt_inr(p99_ref)} global 99th-percentile reference, it is statistically unusual for {cat}."
        )
        detail_label = note if note.lower() not in {"no note", "unknown", ""} else subcat

        candidates.append({
            "dedup_key": f"unusual_tx::{rec.get('tx_id') or (cat + '_' + str(tx_dt.date()) + '_' + str(amt))}",
            "nudge_category": "unusual_large_transaction",
            "sub_rule": "transaction_log_mad_anomaly",
            "scope": "Household Consumption",
            "title": f"Unusual {cat} transaction: {_fmt_inr(amt)} on {tx_dt.date()}",
            "message": (
                f"A {cat} expense of {_fmt_inr(amt)} ({detail_label}) on {tx_dt.date()} stands out from "
                f"{scope_label} (median {_fmt_inr(med_val or 0.0)}, causal Log-MAD z = {z_val:.2f})."
                f"{p99_text} Confirm whether this was a planned one-off purchase."
            ),
            "trigger_source": "unusual_spending.recent_unusual_transactions (Causal Log MAD)",
            "supporting_values": {
                "tx_id": rec.get("tx_id"),
                "date": str(tx_dt.date()),
                "category": cat,
                "subcategory": subcat,
                "note": note,
                "mode": rec.get("mode"),
                "amount_inr": round(amt, 2),
                "baseline_scope": rec.get("baseline_scope"),
                "prior_sample_count": rec.get("prior_sample_count"),
                "baseline_median_inr": med_val,
                "baseline_p95_inr": _safe_float(rec.get("baseline_p95_inr")),
                "log_mad_z": round(z_val, 2),
                "p99_reference_inr": p99_ref,
                "exceeds_p99_reference": exceeds_p99,
            },
            "urgency_hint": "high" if (exceeds_p99 or z_val >= 5.0) else "medium",
            "evidence_basis": {
                "signal_type": "causal_transaction_log_mad",
                "log_mad_z": round(z_val, 2),
                "prior_sample_count": int(rec.get("prior_sample_count") or 0),
                "baseline_scope": rec.get("baseline_scope"),
                "exceeds_p99_reference": exceeds_p99,
            },
            "generation_date": str(as_of_ts.date()),
        })

    wk_anoms = unusual.get("recent_unusual_weeks") or []
    for wk in wk_anoms:
        if not isinstance(wk, dict):
            continue
        wk_end = _parse_date_safe(wk.get("week_end_date"))
        wk_tot = _safe_float(wk.get("total_spending_inr"))
        wk_med = _safe_float(wk.get("hist_median_inr"))
        wk_z = _safe_float(wk.get("rolling_mad_z"))
        if wk_end is None or wk_tot is None or wk_z is None:
            continue
        if wk_end > as_of_ts:
            diagnostics["skipped_future_leakage_items"] += 1
            continue

        candidates.append({
            "dedup_key": f"unusual_week::{wk.get('week')}",
            "nudge_category": "unusual_large_transaction",
            "sub_rule": "weekly_rolling_mad_spike",
            "scope": "Household Consumption",
            "title": f"Unusual weekly consumption spike: {_fmt_inr(wk_tot)} ({wk.get('week')})",
            "message": (
                f"Household consumption in week {wk.get('week')} reached {_fmt_inr(wk_tot)}, sharply above "
                f"the prior 8-week rolling median of {_fmt_inr(wk_med or 0.0)} (Rolling-MAD z = {wk_z:.2f})."
            ),
            "trigger_source": "unusual_spending.recent_unusual_weeks (Causal Rolling MAD)",
            "supporting_values": {
                "week": wk.get("week"),
                "week_end_date": str(wk_end.date()),
                "total_spending_inr": round(wk_tot, 2),
                "hist_median_inr": wk_med,
                "rolling_mad_z": round(wk_z, 2),
            },
            "urgency_hint": "high" if wk_z >= 5.0 else "medium",
            "evidence_basis": {
                "signal_type": "causal_weekly_rolling_mad",
                "rolling_mad_z": round(wk_z, 2),
            },
            "generation_date": str(as_of_ts.date()),
        })

    return candidates


def _gen_behavioural_and_saving_nudges(
    signals: dict,
    as_of_ts: pd.Timestamp,
    prefs: dict,
    diagnostics: dict,
) -> list[dict]:
    candidates = []
    clust = signals.get("clustering") or {}
    base = signals.get("historical_baselines") or {}
    med_m = _safe_float(base.get("monthly_median_inr"))

    m_clust = clust.get("monthly") if isinstance(clust, dict) else None
    if isinstance(m_clust, dict):
        label = str(m_clust.get("cluster_label") or "")
        obs = m_clust.get("observed_features") or {}
        eval_month = m_clust.get("evaluated_month")
        obs_tot = _safe_float(obs.get("total_spending_inr"))
        obs_cnt = int(obs.get("tx_count") or 0)
        obs_avg = _safe_float(obs.get("avg_tx_inr"))
        profiles = m_clust.get("all_cluster_profiles") or {}

        lower_profile = None
        for prof in profiles.values():
            if isinstance(prof, dict) and prof.get("label") != label:
                lower_profile = prof
                break

        if (
            "High-Intensity" in label
            and obs_tot is not None
            and (med_m is None or obs_tot > med_m)
        ):
            comp_str = ""
            if lower_profile is not None:
                comp_str = (
                    f" By comparison, your Modest-Intensity profile averages "
                    f"~{_fmt_inr(lower_profile['centroid_total_spending_inr'])} across ~{lower_profile['centroid_tx_count']:.0f} transactions."
                )
            candidates.append({
                "dedup_key": f"behaviour_monthly_cluster::{eval_month}",
                "nudge_category": "behavioural_and_category_saving",
                "sub_rule": "monthly_high_intensity_regime",
                "scope": "Household Consumption",
                "title": f"{eval_month} matched a high-intensity spending pattern ({obs_cnt} transactions)",
                "message": (
                    f"In {eval_month}, household consumption totaled {_fmt_inr(obs_tot)} across {obs_cnt} transactions "
                    f"(avg {_fmt_inr(obs_avg or 0.0)}/tx), aligning with your High-Intensity Month behaviour profile.{comp_str} "
                    f"Reducing transaction frequency on non-essential days can help shift next month back toward your median ({_fmt_inr(med_m or obs_tot)})."
                ),
                "trigger_source": "clustering.monthly (K-Means A1 Intensity, Centroid-Verified)",
                "supporting_values": {
                    "evaluated_month": eval_month,
                    "cluster_label": label,
                    "observed_total_spending_inr": obs_tot,
                    "observed_tx_count": obs_cnt,
                    "observed_avg_tx_inr": obs_avg,
                    "observed_weekend_ratio": obs.get("weekend_ratio"),
                    "historical_monthly_median_inr": med_m,
                    "test_silhouette": m_clust.get("test_silhouette"),
                },
                "urgency_hint": "low",
                "evidence_basis": {
                    "signal_type": "kmeans_monthly_centroid_profile",
                    "test_silhouette": _safe_float(m_clust.get("test_silhouette")),
                },
                "generation_date": str(as_of_ts.date()),
            })

    w_clust = clust.get("weekly") if isinstance(clust, dict) else None
    if isinstance(w_clust, dict):
        recent_wks = w_clust.get("recent_4_weeks") or []
        profiles = w_clust.get("all_cluster_profiles") or {}
        for wk_rec in recent_wks[-2:]:
            if not isinstance(wk_rec, dict):
                continue
            w_label = str(wk_rec.get("cluster_label") or "")
            w_cid = wk_rec.get("cluster_id")
            if "Dominated" in w_label:
                prof = profiles.get(w_cid) or profiles.get(str(w_cid)) or {}
                dom_cat = prof.get("dominant_category", w_label.split("-")[0])
                dom_share = _safe_float(prof.get("dominant_share"), 0.5)
                candidates.append({
                    "dedup_key": f"behaviour_weekly_cluster::{wk_rec.get('week')}",
                    "nudge_category": "behavioural_and_category_saving",
                    "sub_rule": "weekly_category_dominated_profile",
                    "scope": "Household Consumption",
                    "title": f"Week {wk_rec.get('week')} shifted to a {dom_cat}-dominated mix",
                    "message": (
                        f"Your spending composition in week {wk_rec.get('week')} ({_fmt_inr(wk_rec.get('total_spending_inr', 0.0))}) "
                        f"aligned with the '{w_label}' profile (typical centroid share ~{dom_share * 100:.0f}% {dom_cat}). "
                        f"Check whether this was a one-off need or a recurring cost to budget for."
                    ),
                    "trigger_source": "clustering.weekly (K-Means A2 Composition, Centroid-Verified)",
                    "supporting_values": {
                        "week": wk_rec.get("week"),
                        "week_total_spending_inr": wk_rec.get("total_spending_inr"),
                        "cluster_label": w_label,
                        "centroid_dominant_category": dom_cat,
                        "centroid_dominant_share": dom_share,
                        "test_silhouette": w_clust.get("test_silhouette"),
                    },
                    "urgency_hint": "low",
                    "evidence_basis": {
                        "signal_type": "kmeans_weekly_centroid_profile",
                        "test_silhouette": _safe_float(w_clust.get("test_silhouette")),
                    },
                    "generation_date": str(as_of_ts.date()),
                })
                break

    cats = base.get("categories") if isinstance(base, dict) else None
    if isinstance(cats, dict) and len(cats) > 0:
        cat_candidates = []
        trend_ratio = float(prefs["category_trend_increase_ratio"])
        min_recent = float(prefs["category_min_recent_avg_inr"])
        trim_rate = float(prefs["suggested_trim_rate"])
        min_save = float(prefs["min_monthly_saving_inr"])

        for cat_name, stats in cats.items():
            if not isinstance(stats, dict):
                continue
            r3 = _safe_float(stats.get("recent_3m_avg_inr"), 0.0)
            prior = _safe_float(stats.get("prior_avg_inr"), 0.0)
            share = _safe_float(stats.get("share_of_consumption"), 0.0)
            active_rate = _safe_float(stats.get("active_month_rate"), 0.0)
            tx_cnt = int(stats.get("tx_count") or 0)

            if (
                r3 >= min_recent
                and prior > 0
                and active_rate >= 0.25
                and r3 >= trend_ratio * prior
            ):
                pct_jump = ((r3 - prior) / prior) * 100.0
                est_saving = max(r3 * trim_rate, (r3 - prior) * 0.5)
                cat_candidates.append((
                    est_saving,
                    {
                        "dedup_key": f"category_saving::trend::{cat_name.lower()}",
                        "nudge_category": "behavioural_and_category_saving",
                        "sub_rule": "rising_category_trend",
                        "scope": "Household Consumption",
                        "title": f"{cat_name} spending rose {pct_jump:.0f}% over the last 3 months",
                        "message": (
                            f"Recent 3-month average {cat_name} spending reached {_fmt_inr(r3)}/month vs. "
                            f"{_fmt_inr(prior)}/month earlier (+{pct_jump:.0f}%). Bringing {cat_name} halfway back "
                            f"toward its prior baseline could free up ~{_fmt_inr(est_saving)}/month."
                        ),
                        "trigger_source": "historical_baselines.categories (3M vs Prior)",
                        "supporting_values": {
                            "category": cat_name,
                            "recent_3m_avg_inr": round(r3, 2),
                            "prior_avg_inr": round(prior, 2),
                            "pct_change_vs_prior": round(pct_jump, 1),
                            "active_month_rate": active_rate,
                            "tx_count": tx_cnt,
                            "estimated_monthly_saving_inr": round(est_saving, 2),
                        },
                        "urgency_hint": "medium" if pct_jump >= 50.0 else "low",
                        "evidence_basis": {
                            "signal_type": "category_trend_comparison",
                            "tx_count": tx_cnt,
                            "active_month_rate": active_rate,
                        },
                        "generation_date": str(as_of_ts.date()),
                    },
                ))
            elif (
                cat_name in DISCRETIONARY_CATEGORIES
                and share >= float(prefs["discretionary_share_threshold"])
                and r3 >= min_recent
                and (r3 * trim_rate) >= min_save
            ):
                est_saving = r3 * trim_rate
                cat_candidates.append((
                    est_saving,
                    {
                        "dedup_key": f"category_saving::top_discretionary::{cat_name.lower()}",
                        "nudge_category": "behavioural_and_category_saving",
                        "sub_rule": "top_discretionary_saving_target",
                        "scope": "Household Consumption",
                        "title": f"Save ~{_fmt_inr(est_saving)}/month by trimming {cat_name} by {int(trim_rate * 100)}%",
                        "message": (
                            f"{cat_name} accounts for {share * 100:.1f}% of total household consumption and averaged "
                            f"{_fmt_inr(r3)}/month over the last 3 completed months. A {int(trim_rate * 100)}% reduction "
                            f"would save ~{_fmt_inr(est_saving)}/month (~{_fmt_inr(est_saving * 12)}/year)."
                        ),
                        "trigger_source": "historical_baselines.categories (Share & 3M Avg)",
                        "supporting_values": {
                            "category": cat_name,
                            "share_of_consumption": share,
                            "recent_3m_avg_inr": round(r3, 2),
                            "suggested_trim_rate": trim_rate,
                            "estimated_monthly_saving_inr": round(est_saving, 2),
                            "tx_count": tx_cnt,
                        },
                        "urgency_hint": "low",
                        "evidence_basis": {
                            "signal_type": "category_share_baseline",
                            "tx_count": tx_cnt,
                            "active_month_rate": active_rate,
                        },
                        "generation_date": str(as_of_ts.date()),
                    },
                ))

        cat_candidates.sort(key=lambda pair: (-pair[0], pair[1]["dedup_key"]))
        for _, cand in cat_candidates[: int(prefs["max_category_saving_nudges"])]:
            candidates.append(cand)

    return candidates


def _gen_payment_mode_and_commitment_nudges(
    signals: dict,
    as_of_ts: pd.Timestamp,
    prefs: dict,
    diagnostics: dict,
) -> list[dict]:
    pm = signals.get("payment_mode_summaries")
    rec = signals.get("recurring_payments")
    base = signals.get("historical_baselines")
    if not isinstance(pm, dict):
        return []

    candidates = []
    cons_all = pm.get("household_consumption_all_time") or {}
    cons_90 = pm.get("household_consumption_last_90d") or {}
    scope_tot = pm.get("scope_totals_to_date") or {}

    tx_90 = int(cons_90.get("total_tx") or 0)
    tot_90 = _safe_float(cons_90.get("total_inr"), 0.0)
    cash_all = _safe_float(cons_all.get("cash_share_inr"))
    cash_90 = _safe_float(cons_90.get("cash_share_inr"))

    if (
        tx_90 >= int(prefs["min_90d_tx_for_mode_nudge"])
        and cash_90 is not None
        and cash_all is not None
    ):
        cash_jump = cash_90 - cash_all
        if cash_90 >= float(prefs["cash_share_high_threshold"]) or cash_jump >= float(prefs["cash_share_jump_threshold"]):
            cash_inr_90 = round(tot_90 * cash_90, 2)
            candidates.append({
                "dedup_key": f"payment_mode::cash_share::{as_of_ts.to_period('M')}",
                "nudge_category": "payment_mode_and_commitment",
                "sub_rule": "consumption_cash_share_elevated",
                "scope": "Household Consumption",
                "title": f"Cash made up {cash_90 * 100:.1f}% of consumption in the last 90 days",
                "message": (
                    f"Over the last 90 days, {_fmt_inr(cash_inr_90)} ({cash_90 * 100:.1f}%) of household consumption "
                    f"was paid in Cash vs. {cash_all * 100:.1f}% historically ({cash_jump * 100:+.1f} pp). "
                    f"Shifting repeatable cash expenses to traceable digital modes improves automated tracking and statement visibility."
                ),
                "trigger_source": "payment_mode_summaries.household_consumption_last_90d",
                "supporting_values": {
                    "last_90d_tx_count": tx_90,
                    "last_90d_consumption_inr": round(tot_90, 2),
                    "last_90d_cash_inr": cash_inr_90,
                    "last_90d_cash_share": round(cash_90, 4),
                    "all_time_cash_share": round(cash_all, 4),
                    "cash_share_change_pp": round(cash_jump * 100.0, 2),
                },
                "urgency_hint": "low",
                "evidence_basis": {
                    "signal_type": "payment_mode_90d_shift",
                    "tx_count": tx_90,
                },
                "generation_date": str(as_of_ts.date()),
            })

        by_mode_90 = cons_90.get("by_mode") or {}
        for mode_name, m_stats in by_mode_90.items():
            if str(mode_name).lower() == "cash":
                continue
            m_share = _safe_float(m_stats.get("share_inr"), 0.0)
            m_tot = _safe_float(m_stats.get("total_inr"), 0.0)
            if (
                m_share >= float(prefs["mode_concentration_threshold"])
                and m_tot >= float(prefs["mode_concentration_min_inr"])
            ):
                candidates.append({
                    "dedup_key": f"payment_mode::concentration::{str(mode_name).lower()}::{as_of_ts.to_period('M')}",
                    "nudge_category": "payment_mode_and_commitment",
                    "sub_rule": "single_mode_concentration",
                    "scope": "Household Consumption",
                    "title": f"{mode_name} carried {m_share * 100:.1f}% of recent household consumption",
                    "message": (
                        f"{_fmt_inr(m_tot)} ({m_share * 100:.1f}% of last-90-day household consumption) flowed through "
                        f"{mode_name}. Review its billing cycle and statement regularly to avoid unexpected lump-sum outflows."
                    ),
                    "trigger_source": "payment_mode_summaries.household_consumption_last_90d",
                    "supporting_values": {
                        "dominant_mode": mode_name,
                        "mode_90d_total_inr": round(m_tot, 2),
                        "mode_90d_share": round(m_share, 4),
                        "mode_90d_tx_count": int(m_stats.get("tx_count") or 0),
                    },
                    "urgency_hint": "low",
                    "evidence_basis": {
                        "signal_type": "payment_mode_concentration",
                        "tx_count": int(m_stats.get("tx_count") or 0),
                    },
                    "generation_date": str(as_of_ts.date()),
                })
                break

    if isinstance(rec, dict):
        by_scope = rec.get("active_monthly_equivalent_by_scope") or {}
        fin_rec_mo = _safe_float(by_scope.get("Financial Commitment / Transfer"), 0.0)
        cons_rec_mo = _safe_float(by_scope.get("Household Consumption"), 0.0)
        med_m = _safe_float(base.get("monthly_median_inr")) if isinstance(base, dict) else None
        commit_ratio = _safe_float(scope_tot.get("commitment_to_total_outflow_ratio"))

        if fin_rec_mo > 0:
            est_total_liquidity = fin_rec_mo + (med_m if med_m is not None else cons_rec_mo)
            candidates.append({
                "dedup_key": f"commitment_liquidity::{as_of_ts.to_period('M')}",
                "nudge_category": "payment_mode_and_commitment",
                "sub_rule": "recurring_commitment_liquidity_load",
                "scope": "Financial Commitment / Transfer",
                "title": f"Active recurring commitments require ~{_fmt_inr(fin_rec_mo)}/month (separate from living expenses)",
                "message": (
                    f"Active recurring investments, savings transfers, and insurance total ~{_fmt_inr(fin_rec_mo)}/month "
                    f"(vs. ~{_fmt_inr(cons_rec_mo)}/month in recurring household subscriptions). "
                    f"These are wealth/protection commitments rather than consumption, but combined with median living "
                    f"expenses ({_fmt_inr(med_m or 0.0)}/month), keep ~{_fmt_inr(est_total_liquidity)}/month in planned liquidity."
                ),
                "trigger_source": "recurring_payments + payment_mode_summaries + historical_baselines",
                "supporting_values": {
                    "active_financial_commitment_monthly_equiv_inr": round(fin_rec_mo, 2),
                    "active_consumption_recurring_monthly_equiv_inr": round(cons_rec_mo, 2),
                    "historical_monthly_consumption_median_inr": med_m,
                    "estimated_combined_monthly_liquidity_inr": round(est_total_liquidity, 2),
                    "all_time_commitment_to_outflow_ratio": commit_ratio,
                },
                "urgency_hint": "medium" if (med_m is not None and fin_rec_mo >= med_m) else "low",
                "evidence_basis": {
                    "signal_type": "recurring_commitment_aggregation",
                    "active_recurring_count": int(rec.get("active_count") or 0),
                },
                "generation_date": str(as_of_ts.date()),
            })

    return candidates


def generate_candidate_nudges(
    signals: dict | None,
    as_of_date=None,
    user_preferences: dict | None = None,
) -> dict:
    """
    Run all five ForeSight nudge rule categories deterministically on standardised signals.
    Returns deduplicated candidate nudges plus diagnostics prior to prioritisation.
    """
    if not isinstance(signals, dict):
        return {
            "as_of_date": str(_parse_date_safe(as_of_date).date()) if _parse_date_safe(as_of_date) is not None else None,
            "candidates": [],
            "diagnostics": {"error": "Invalid or missing signals dictionary.", "duplicates_removed": 0},
        }

    as_of_ts = _parse_date_safe(as_of_date) or _parse_date_safe(signals.get("as_of_date"))
    if as_of_ts is None:
        return {
            "as_of_date": None,
            "candidates": [],
            "diagnostics": {"error": "Invalid or missing as_of_date.", "duplicates_removed": 0},
        }

    prefs = _merge_preferences(user_preferences)
    diagnostics = {
        "skipped_historical_recurring": 0,
        "skipped_future_leakage_items": 0,
        "skipped_invalid_records": 0,
        "duplicates_removed": 0,
        "p99_reference_not_flagged_as_anomaly": [],
    }

    raw_candidates = []
    raw_candidates.extend(_gen_upcoming_recurring_nudges(signals, as_of_ts, prefs, diagnostics))
    raw_candidates.extend(_gen_monthly_overspend_forecast_nudges(signals, as_of_ts, prefs, diagnostics))
    raw_candidates.extend(_gen_unusual_spending_nudges(signals, as_of_ts, prefs, diagnostics))
    raw_candidates.extend(_gen_behavioural_and_saving_nudges(signals, as_of_ts, prefs, diagnostics))
    raw_candidates.extend(_gen_payment_mode_and_commitment_nudges(signals, as_of_ts, prefs, diagnostics))

    seen_keys = set()
    deduped = []
    for cand in raw_candidates:
        dk = cand["dedup_key"]
        if dk in seen_keys:
            diagnostics["duplicates_removed"] += 1
            continue
        seen_keys.add(dk)
        deduped.append(cand)

    return {
        "as_of_date": str(as_of_ts.date()),
        "candidates": deduped,
        "diagnostics": diagnostics,
    }


# ============================================================
# 4. PRIORITISATION, EXPLAINABILITY & MAIN ENTRY POINT
# ============================================================
def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas scalars and NaNs into pure JSON-safe Python primitives."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else round(val, 4)
    if isinstance(obj, pd.Timestamp):
        return str(obj.date())
    return obj


def _make_nudge_id(dedup_key: str) -> str:
    """Create a short, deterministic identifier from a candidate's dedup_key."""
    digest = hashlib.sha1(dedup_key.encode("utf-8")).hexdigest()[:10].upper()
    return f"FSN-{digest}"


def assess_evidence_strength(candidate: dict) -> tuple[str, str]:
    """
    Grade Evidence Strength ('Strong', 'Moderate', 'Weak') strictly from data support
    and statistical/model reliability — completely independent of urgency or rupee size.
    """
    basis = candidate.get("evidence_basis") or {}
    sig_type = str(basis.get("signal_type") or "")

    if sig_type == "recurring_heuristic_score":
        rec_label = str(basis.get("recurring_evidence_label") or "")
        rec_score = float(basis.get("recurring_evidence_score") or 0.0)
        cycles = int(basis.get("observed_cycles") or 0)
        if rec_label == "Strong" or (rec_score >= 75.0 and cycles >= 3):
            return "Strong", f"Recurring detector rated Strong ({rec_score:.1f}/100 heuristic score across {cycles} cycles)."
        if rec_label == "Moderate" or rec_score >= 55.0:
            return "Moderate", f"Recurring detector rated Moderate ({rec_score:.1f}/100 heuristic score across {cycles} cycles)."
        return "Weak", f"Limited recurring history ({rec_score:.1f}/100 across {cycles} cycle(s))."

    if sig_type == "actual_consumption_vs_baseline":
        months = int(basis.get("completed_month_count") or 0)
        uses_budget = bool(basis.get("uses_user_budget", False))
        if uses_budget:
            return "Strong", "Observed actual consumption directly compared against explicit user monthly budget."
        if months >= 12:
            return "Strong", f"Observed actual consumption compared against {months} completed historical months."
        if months >= 6:
            return "Moderate", f"Observed actual consumption compared against {months} completed historical months."
        return "Weak", f"Short historical baseline ({months} completed month(s))."

    if sig_type == "linear_month_pace_projection":
        days = int(basis.get("days_elapsed_in_month") or 0)
        months = int(basis.get("completed_month_count") or 0)
        if days >= 14 and months >= 12:
            return "Moderate", f"Linear pace extrapolation over {days} elapsed days against {months} historical months."
        return "Weak", f"Early-month linear extrapolation ({days} days elapsed); month-end total remains uncertain."

    if sig_type == "naive_monthly_forecast_baseline":
        months = int(basis.get("completed_month_count") or 0)
        high_mae = bool(basis.get("naive_mae_high", False))
        if high_mae:
            return "Weak", "Naive baseline repeats last month and has high historical MAE relative to median monthly spend."
        if months >= 12:
            return "Moderate", f"Naive monthly baseline computed from {months} completed months."
        return "Weak", f"Naive monthly baseline with short history ({months} month(s))."

    if sig_type == "weekly_rolling_median_comparison":
        win = int(basis.get("rolling_window_weeks") or 0)
        if win >= 7:
            return "Moderate", f"Observed week compared against validated {win}-week rolling median baseline."
        return "Weak", f"Short weekly rolling window ({win} weeks)."

    if sig_type == "causal_transaction_log_mad":
        z = float(basis.get("log_mad_z") or 0.0)
        n_prior = int(basis.get("prior_sample_count") or 0)
        b_scope = str(basis.get("baseline_scope") or "")
        if z >= 4.5 and n_prior >= 20 and b_scope == "category_log_mad":
            return "Strong", f"Causal category Log-MAD z = {z:.2f} backed by {n_prior} prior category transactions."
        if z >= 3.5 and n_prior >= 20:
            return "Moderate", f"Causal Log-MAD z = {z:.2f} ({b_scope}, {n_prior} prior transactions)."
        return "Weak", f"Borderline or sparse-sample Log-MAD signal (z = {z:.2f}, n = {n_prior})."

    if sig_type == "causal_weekly_rolling_mad":
        z = float(basis.get("rolling_mad_z") or 0.0)
        if z >= 4.5:
            return "Strong", f"Causal 8-week Rolling-MAD z = {z:.2f} well above 3.5 anomaly threshold."
        if z >= 3.5:
            return "Moderate", f"Causal 8-week Rolling-MAD z = {z:.2f} above 3.5 anomaly threshold."
        return "Weak", f"Borderline weekly MAD z = {z:.2f}."

    if sig_type in {"kmeans_monthly_centroid_profile", "kmeans_weekly_centroid_profile"}:
        sil = _safe_float(basis.get("test_silhouette"))
        if sil is not None and sil >= 0.70:
            return "Strong", f"Centroid-verified K-Means profile with strong holdout separation (test silhouette = {sil:.3f})."
        if sil is not None and sil >= 0.40:
            return "Moderate", f"Centroid-verified K-Means profile with moderate holdout separation (test silhouette = {sil:.3f})."
        return "Weak", "Exploratory K-Means behavioural profile (silhouette unavailable or below 0.40)."

    if sig_type in {"category_trend_comparison", "category_share_baseline"}:
        tx_cnt = int(basis.get("tx_count") or 0)
        act_rate = float(basis.get("active_month_rate") or 0.0)
        if tx_cnt >= 30 and act_rate >= 0.60:
            return "Strong", f"Consistent category history ({tx_cnt} transactions, active in {act_rate * 100:.0f}% of months)."
        if tx_cnt >= 10:
            return "Moderate", f"Moderate category sample ({tx_cnt} transactions, active in {act_rate * 100:.0f}% of months)."
        return "Weak", f"Sparse category history ({tx_cnt} transactions)."

    if sig_type in {"payment_mode_90d_shift", "payment_mode_concentration"}:
        tx_cnt = int(basis.get("tx_count") or 0)
        if tx_cnt >= 25:
            return "Strong", f"Directly observed across {tx_cnt} consumption transactions in the last 90 days."
        if tx_cnt >= 10:
            return "Moderate", f"Observed across {tx_cnt} consumption transactions in the last 90 days."
        return "Weak", f"Small 90-day transaction sample ({tx_cnt} transactions)."

    if sig_type == "recurring_commitment_aggregation":
        n_act = int(basis.get("active_recurring_count") or 0)
        if n_act >= 3:
            return "Strong", f"Aggregated from {n_act} active recurring obligations detected by Feature 7."
        if n_act >= 1:
            return "Moderate", f"Aggregated from {n_act} active recurring obligation(s)."
        return "Weak", "No active recurring obligations available."

    return "Weak", "Default fallback evidence grade (unrecognised signal basis)."


def assess_priority(candidate: dict) -> tuple[str, float, str]:
    """
    Determine Priority ('High', 'Medium', 'Low') and a deterministic heuristic ranking score
    strictly from action urgency and financial impact — independent of Evidence Strength.
    """
    sub_rule = str(candidate.get("sub_rule") or "")
    urgency_hint = str(candidate.get("urgency_hint") or "low").lower()
    sv = candidate.get("supporting_values") or {}

    base_map = {"high": 70.0, "medium": 45.0, "low": 20.0}
    score = base_map.get(urgency_hint, 20.0)
    reasons = [f"base urgency='{urgency_hint}'"]

    if candidate.get("nudge_category") == "upcoming_recurring_payment":
        days = sv.get("days_until_next")
        amt = _safe_float(sv.get("expected_next_amount_inr"), 0.0)
        if isinstance(days, (int, float)):
            if days < 0:
                score += 15.0
                reasons.append(f"{abs(int(days))}d past usual cycle")
            elif days <= 3:
                score += 18.0
                reasons.append(f"due in {int(days)}d")
            elif days <= 7:
                score += 10.0
                reasons.append(f"due within 7d ({int(days)}d)")
        if amt >= 10000.0:
            score += 12.0
            reasons.append(f"large obligation ({_fmt_inr(amt)})")
        elif amt >= 5000.0:
            score += 6.0
            reasons.append(f"significant obligation ({_fmt_inr(amt)})")

    elif sub_rule == "current_month_exceeded_ceiling":
        over_pct = _safe_float(sv.get("over_ceiling_pct"), 0.0)
        if over_pct >= 30.0:
            score += 15.0
            reasons.append(f"{over_pct:.1f}% above ceiling")
        else:
            score += 8.0
            reasons.append(f"{over_pct:.1f}% above ceiling")

    elif sub_rule == "current_month_pace_alert":
        proj = _safe_float(sv.get("projected_month_end_linear_inr"), 0.0)
        ceil = _safe_float(sv.get("reference_ceiling_inr"), 1.0)
        if ceil > 0 and proj >= 1.30 * ceil:
            score += 10.0
            reasons.append("projected spend >= 30% above ceiling")

    elif sub_rule == "transaction_log_mad_anomaly":
        amt = _safe_float(sv.get("amount_inr"), 0.0)
        if sv.get("exceeds_p99_reference"):
            score += 12.0
            reasons.append("exceeds ₹5,000 P99 reference")
        if amt >= 10000.0:
            score += 8.0
            reasons.append(f"high rupee impact ({_fmt_inr(amt)})")

    elif sub_rule == "weekly_rolling_mad_spike":
        tot = _safe_float(sv.get("total_spending_inr"), 0.0)
        med = _safe_float(sv.get("hist_median_inr"), 1.0)
        if med and med > 0 and tot >= 2.0 * med:
            score += 12.0
            reasons.append("weekly spend >= 2x rolling median")

    elif candidate.get("nudge_category") == "behavioural_and_category_saving":
        est_save = _safe_float(sv.get("estimated_monthly_saving_inr"), 0.0)
        if est_save >= 1000.0:
            score += 10.0
            reasons.append(f"savings potential >= ₹1,000/mo ({_fmt_inr(est_save)})")
        elif est_save >= 500.0:
            score += 5.0
            reasons.append(f"savings potential >= ₹500/mo ({_fmt_inr(est_save)})")

    elif sub_rule == "recurring_commitment_liquidity_load":
        fin_mo = _safe_float(sv.get("active_financial_commitment_monthly_equiv_inr"), 0.0)
        if fin_mo >= 20000.0:
            score += 10.0
            reasons.append(f"large fixed monthly commitment load ({_fmt_inr(fin_mo)}/mo)")

    score = round(min(100.0, max(0.0, score)), 1)
    if score >= 65.0:
        priority = "High"
    elif score >= 40.0:
        priority = "Medium"
    else:
        priority = "Low"

    return priority, score, "; ".join(reasons)


def generate_nudges(
    signals: dict | None,
    as_of_date=None,
    user_preferences: dict | None = None,
) -> dict:
    """
    Main ForeSight Intelligent Nudge Engine entry point.
    Combines standardised ForeSight signals into explainable, prioritised, deterministic nudges.
    """
    if as_of_date is not None:
        explicit_ts = _parse_date_safe(as_of_date)
        if explicit_ts is None:
            return {
                "as_of_date": None,
                "nudge_count": 0,
                "nudges": [],
                "summary": {"by_priority": {}, "by_evidence_strength": {}, "by_category": {}, "by_scope": {}},
                "metadata": {
                    "scoring_disclaimer": SCORING_DISCLAIMER,
                    "signal_status": signals.get("signal_status", {}) if isinstance(signals, dict) else {},
                    "diagnostics": {"error": f"Invalid as_of_date provided: {as_of_date!r}", "duplicates_removed": 0},
                },
            }
        effective_as_of = str(explicit_ts.date())
    else:
        sig_ts = _parse_date_safe(signals.get("as_of_date")) if isinstance(signals, dict) else None
        effective_as_of = str(sig_ts.date()) if sig_ts is not None else None

    cand_result = generate_candidate_nudges(
        signals=signals,
        as_of_date=effective_as_of,
        user_preferences=user_preferences,
    )
    candidates = cand_result.get("candidates") or []
    diagnostics = dict(cand_result.get("diagnostics") or {})

    prefs_in = user_preferences if isinstance(user_preferences, dict) else {}
    muted_cats = set(prefs_in.get("muted_categories") or [])
    min_ev = prefs_in.get("min_evidence_strength")
    max_nudges = prefs_in.get("max_nudges")
    if min_ev not in VALID_EVIDENCE_LEVELS:
        min_ev = None

    packaged = []
    filtered_out = 0

    for cand in candidates:
        if cand["nudge_category"] in muted_cats:
            filtered_out += 1
            continue

        ev_strength, ev_rationale = assess_evidence_strength(cand)
        if min_ev is not None and EVIDENCE_ORDER[ev_strength] > EVIDENCE_ORDER[min_ev]:
            filtered_out += 1
            continue

        priority, rank_score, pri_rationale = assess_priority(cand)

        packaged.append({
            "nudge_id": _make_nudge_id(cand["dedup_key"]),
            "dedup_key": cand["dedup_key"],
            "nudge_category": cand["nudge_category"],
            "sub_rule": cand["sub_rule"],
            "scope": cand["scope"],
            "title": cand["title"],
            "message": cand["message"],
            "priority": priority,
            "evidence_strength": ev_strength,
            "trigger_source": cand["trigger_source"],
            "supporting_values": _to_json_safe(cand["supporting_values"]),
            "generation_date": cand["generation_date"],
            "priority_rationale": pri_rationale,
            "evidence_rationale": ev_rationale,
            "ranking_heuristic_score": rank_score,
        })

    packaged.sort(
        key=lambda n: (
            PRIORITY_ORDER[n["priority"]],
            -n["ranking_heuristic_score"],
            EVIDENCE_ORDER[n["evidence_strength"]],
            n["nudge_category"],
            n["dedup_key"],
        )
    )

    if isinstance(max_nudges, int) and max_nudges >= 0:
        if len(packaged) > max_nudges:
            diagnostics["truncated_by_max_nudges"] = len(packaged) - max_nudges
            packaged = packaged[:max_nudges]

    diagnostics["filtered_by_user_preferences"] = filtered_out

    def _count_by(field: str) -> dict:
        counts = {}
        for n in packaged:
            val = n[field]
            counts[val] = counts.get(val, 0) + 1
        return counts

    return {
        "as_of_date": cand_result.get("as_of_date"),
        "nudge_count": len(packaged),
        "nudges": packaged,
        "summary": {
            "by_priority": _count_by("priority"),
            "by_evidence_strength": _count_by("evidence_strength"),
            "by_category": _count_by("nudge_category"),
            "by_scope": _count_by("scope"),
        },
        "metadata": {
            "scoring_disclaimer": SCORING_DISCLAIMER,
            "signal_status": signals.get("signal_status", {}) if isinstance(signals, dict) else {},
            "diagnostics": _to_json_safe(diagnostics),
        },
    }
