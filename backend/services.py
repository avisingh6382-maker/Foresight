"""ForeSight ML & Cash-Flow Service Layer.

Connects the validated Python modules in `src/` and trained artifacts in `models/`
to the FastAPI REST API, preserving strict causal slicing, scope separation,
and deterministic reproducibility.
"""

from __future__ import annotations

import csv
import io
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cashflow import predict_zero_balance_day
from src.forecasting.monthly_forecasting import forecast_monthly_spending
from src.forecasting.weekly_forecasting import forecast_next_week
from src.nudge.nudge_generator import (
    build_unified_signals,
    generate_nudges,
    load_verified_transactions,
)
from src.planner import (
    compare_what_if_scenarios,
    compute_causal_category_baselines,
    run_what_if_scenario,
    solve_required_weekly_cut_to_avoid_zero,
)
from src.recurring.recurring_detector import MONTHLY_MULTIPLIER, detect_recurring_payments

MODELS_DIR = PROJECT_ROOT / "models"
PREDICTIONS_DIR = PROJECT_ROOT / "data" / "predictions"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "Daily Household Transactions.csv"
FEEDBACK_DIR = PROJECT_ROOT / "data" / "feedback"
FEEDBACK_CSV_PATH = FEEDBACK_DIR / "user_expense_feedback.csv"
ANOMALY_REVIEWS_PATH = FEEDBACK_DIR / "anomaly_reviews.json"


def _patch_sklearn_imputers(obj: Any) -> Any:
    """Restore `_fill_dtype` on unpickled sklearn 1.7.2 SimpleImputer instances under 1.9+."""
    if isinstance(obj, SimpleImputer) and not hasattr(obj, "_fill_dtype"):
        if hasattr(obj, "statistics_") and obj.statistics_ is not None:
            obj._fill_dtype = obj.statistics_.dtype
    if hasattr(obj, "steps"):
        for _, step in obj.steps:
            _patch_sklearn_imputers(step)
    if hasattr(obj, "transformers_"):
        for _, trans, _ in obj.transformers_:
            _patch_sklearn_imputers(trans)
    if hasattr(obj, "transformer_list"):
        for _, trans in obj.transformer_list:
            _patch_sklearn_imputers(trans)
    return obj


def _json_clean(val: Any) -> Any:
    """Recursively convert numpy/pandas scalars and NaNs into JSON-safe Python primitives."""
    if val is None:
        return None
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    if isinstance(val, (pd.Timestamp,)):
        return None if pd.isna(val) else val.strftime("%Y-%m-%d")
    if isinstance(val, dict):
        return {str(k): _json_clean(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_clean(v) for v in val]
    if pd.isna(val):
        return None
    return val


class ForeSightEngine:
    """Stateful singleton managing verified transactions, trained models, and cached signals."""

    def __init__(self) -> None:
        self.base_df, self.base_audit = load_verified_transactions(RAW_CSV_PATH)
        self.active_df: pd.DataFrame = self.base_df.copy()
        self.active_audit: dict[str, Any] = dict(self.base_audit)
        self.dataset_source: str = "default_household_ledger"
        self.dataset_version: int = 1

        self._signals_cache: dict[tuple[int, str], dict[str, Any]] = {}
        self._recurring_cache: dict[tuple[int, str], pd.DataFrame] = {}
        self._active_recurring_override_cache: dict[tuple[int, str], list[dict[str, Any]]] = {}

        # Active session controls (in-memory + data/feedback persistence)
        self.canceled_merchants: set[str] = set()
        self.dismissed_nudge_ids: set[str] = set()
        self.anomaly_reviews: dict[str, str] = self._load_anomaly_reviews()

        self.models: dict[str, Any] = {}
        self.model_status: dict[str, dict[str, Any]] = {}
        self._load_models()

    def _load_anomaly_reviews(self) -> dict[str, str]:
        if ANOMALY_REVIEWS_PATH.exists():
            try:
                data = json.loads(ANOMALY_REVIEWS_PATH.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return {str(k): str(v) for k, v in data.items()}
            except Exception:
                pass
        return {}

    def _invalidate_caches(self) -> None:
        self._signals_cache.clear()
        self._recurring_cache.clear()
        self._active_recurring_override_cache.clear()

    def _load_models(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # 1. Expense classifier
            meta_path = MODELS_DIR / "foresight_expense_classifier_metadata.json"
            clf_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            clf_path = MODELS_DIR / "foresight_expense_classifier.joblib"
            try:
                clf = _patch_sklearn_imputers(joblib.load(clf_path))
                smoke = pd.DataFrame([
                    {"Note": "lunch", "Amount": 120.0, "Mode": "Cash", "DayOfWeek": 2, "Month": 9}
                ])
                _ = clf.predict(smoke)
                self.models["expense_classifier"] = clf
                self.models["expense_classifier_meta"] = clf_meta
                self.model_status["expense_classifier"] = {
                    "loaded": True,
                    "name": clf_meta.get("model_name", "LinearSVC TF-IDF"),
                    "accuracy": clf_meta.get("accuracy"),
                    "weighted_f1": clf_meta.get("weighted_f1"),
                    "macro_f1": clf_meta.get("macro_f1"),
                    "categories_count": len(clf_meta.get("categories", [])),
                    "compat_note": "SimpleImputer._fill_dtype compat shim applied for scikit-learn 1.9+",
                }
            except Exception as exc:
                self.model_status["expense_classifier"] = {"loaded": False, "error": str(exc)}

            # 2. Clustering & forecasting bundles
            for key, fname in [
                ("monthly_clustering", "monthly_clustering_bundle.joblib"),
                ("weekly_clustering", "weekly_clustering_bundle.joblib"),
                ("monthly_forecasting", "monthly_forecasting_bundle.joblib"),
                ("weekly_forecasting", "weekly_forecasting_bundle.joblib"),
                ("weekly_ai_discovery", "weekly_ai_discovery_report.joblib"),
                ("weekly_ai_research", "weekly_ai_research_bundle.joblib"),
            ]:
                p = MODELS_DIR / fname
                try:
                    obj = joblib.load(p)
                    self.models[key] = obj
                    self.model_status[key] = {"loaded": True, "file": fname}
                except Exception as exc:
                    self.model_status[key] = {"loaded": False, "file": fname, "error": str(exc)}

            # 3. Research candidate (known sklearn 1.7 _loss incompatibility)
            p_cand = MODELS_DIR / "weekly_ai_research_candidate.joblib"
            try:
                self.models["weekly_ai_candidate"] = joblib.load(p_cand)
                self.model_status["weekly_ai_candidate"] = {"loaded": True, "research_only": True}
            except Exception as exc:
                self.model_status["weekly_ai_candidate"] = {
                    "loaded": False,
                    "research_only": True,
                    "production_approved": False,
                    "note": f"Not used in production (Rolling Median 7 outperformed it): {type(exc).__name__}",
                }

    def resolve_as_of_date(self, as_of_date: str | None) -> str:
        max_dt = self.active_df["Tx_Date"].max()
        min_dt = self.active_df["Tx_Date"].min()
        if not as_of_date:
            return str(max_dt.date())
        ts = pd.to_datetime(as_of_date, errors="coerce")
        if pd.isna(ts):
            return str(max_dt.date())
        ts = ts.normalize()
        if ts > max_dt:
            ts = max_dt
        if ts < min_dt:
            ts = min_dt
        return str(ts.date())

    def get_recurring_df(self, as_of_date: str) -> pd.DataFrame:
        key = (self.dataset_version, as_of_date)
        if key not in self._recurring_cache:
            as_of_ts = pd.Timestamp(as_of_date).normalize()
            outgoing = self.active_df[
                (self.active_df["Tx_Date"] <= as_of_ts)
                & (self.active_df["Payment_Scope"].isin(["Household Consumption", "Financial Commitment / Transfer"]))
            ].copy()
            rec_all = detect_recurring_payments(outgoing, as_of_date=as_of_ts)
            if len(rec_all) > 0:
                rec_all["Monthly_Equivalent_INR"] = np.where(
                    rec_all["Is_Recurring"],
                    (rec_all["Expected_Next_Amount"] * rec_all["Detected_Frequency"].map(MONTHLY_MULTIPLIER)).round(2),
                    0.0,
                )
                rec_all["Days_Until_Next"] = (rec_all["Expected_Next_Date"] - as_of_ts).dt.days
            self._recurring_cache[key] = rec_all
        return self._recurring_cache[key]

    def get_active_recurring_override(self, as_of_date: str) -> list[dict[str, Any]]:
        """Cached active recurring records formatted identically to `_get_active_recurring_as_of`."""
        key = (self.dataset_version, str(as_of_date))
        if key not in self._active_recurring_override_cache:
            rec_df = self.get_recurring_df(as_of_date)
            if len(rec_df) > 0:
                active_df = rec_df[
                    (rec_df["Status"] == "Active")
                    & (rec_df["Evidence_Label"].isin(["Strong", "Moderate"]))
                ].copy()
                self._active_recurring_override_cache[key] = active_df.to_dict(orient="records")
            else:
                self._active_recurring_override_cache[key] = []
        base_records = self._active_recurring_override_cache[key]
        if not self.canceled_merchants:
            return list(base_records)
        return [r for r in base_records if r.get("Merchant_Key") not in self.canceled_merchants]

    def get_signals(self, as_of_date: str) -> dict[str, Any]:
        key = (self.dataset_version, as_of_date)
        if key not in self._signals_cache:
            rec_df = self.get_recurring_df(as_of_date)
            precomputed_active = []
            if len(rec_df) > 0:
                act = rec_df[
                    (rec_df["Is_Recurring"])
                    & (rec_df["Status"] == "Active")
                    & (~rec_df["Merchant_Key"].isin(self.canceled_merchants))
                ].sort_values("Expected_Next_Date")
                for _, r in act.iterrows():
                    precomputed_active.append({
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

            sigs = build_unified_signals(
                df_transactions=self.active_df,
                as_of_date=as_of_date,
                project_root=PROJECT_ROOT,
                include_models=True,
                precomputed_recurring=precomputed_active,
            )
            # Reconcile recurring totals when precomputed is passed
            if sigs.get("recurring_payments"):
                hist_cnt = int(((rec_df["Is_Recurring"]) & (rec_df["Status"] != "Active")).sum()) if len(rec_df) > 0 else 0
                scope_totals: dict[str, float] = {}
                tot_eq = 0.0
                for item in precomputed_active:
                    sc = item["Payment_Scope"]
                    eq = float(item.get("Monthly_Equivalent_INR") or 0.0)
                    scope_totals[sc] = round(scope_totals.get(sc, 0.0) + eq, 2)
                    tot_eq += eq
                sigs["recurring_payments"]["historical_count"] = hist_cnt
                sigs["recurring_payments"]["total_active_monthly_equivalent_inr"] = round(tot_eq, 2)
                sigs["recurring_payments"]["active_monthly_equivalent_by_scope"] = scope_totals
                sigs["recurring_payments"]["source"] = "src.recurring.recurring_detector"
            self._signals_cache[key] = sigs
        return self._signals_cache[key]

    def get_health(self) -> dict[str, Any]:
        return _json_clean({
            "status": "ok",
            "project": "FORESIGHT",
            "dataset_source": self.dataset_source,
            "dataset_version": self.dataset_version,
            "dataset_audit": self.active_audit,
            "date_bounds": {
                "min_date": str(self.active_df["Tx_Date"].min().date()),
                "max_date": str(self.active_df["Tx_Date"].max().date()),
            },
            "models": self.model_status,
        })

    def get_overview(self, as_of_date: str | None = None, months: int = 18) -> dict[str, Any]:
        as_of = self.resolve_as_of_date(as_of_date)
        as_of_ts = pd.Timestamp(as_of).normalize()
        df = self.active_df[self.active_df["Tx_Date"] <= as_of_ts].copy()
        sigs = self.get_signals(as_of)
        nudges_res = generate_nudges(sigs, as_of_date=as_of)

        df["Month_Str"] = df["Tx_Date"].dt.to_period("M").astype(str)
        monthly_piv = (
            df.pivot_table(index="Month_Str", columns="Payment_Scope", values="Amount", aggfunc="sum", fill_value=0.0)
            .sort_index()
        )
        all_months = pd.period_range(df["Tx_Date"].min().to_period("M"), as_of_ts.to_period("M"), freq="M").astype(str)
        monthly_piv = monthly_piv.reindex(all_months, fill_value=0.0)
        tail_piv = monthly_piv.tail(max(3, min(months, 48)))

        monthly_series = []
        for m_str, row in tail_piv.iterrows():
            cons = float(row.get("Household Consumption", 0.0))
            inc = float(row.get("Income", 0.0))
            fin = float(row.get("Financial Commitment / Transfer", 0.0))
            monthly_series.append({
                "month": m_str,
                "consumption_inr": round(cons, 2),
                "income_inr": round(inc, 2),
                "commitments_inr": round(fin, 2),
                "net_inr": round(inc - cons - fin, 2),
            })

        # Top categories (Household Consumption)
        cons_df = df[df["Payment_Scope"] == "Household Consumption"]
        cat_grp = (
            cons_df.groupby("Category_Clean")["Amount"]
            .agg(["count", "sum", "median"])
            .sort_values("sum", ascending=False)
        )
        cons_total = float(cons_df["Amount"].sum())
        top_categories = [
            {
                "category": cat,
                "tx_count": int(r["count"]),
                "total_inr": round(float(r["sum"]), 2),
                "median_inr": round(float(r["median"]), 2),
                "share_pct": round(float(r["sum"]) / max(cons_total, 1e-9) * 100.0, 2),
            }
            for cat, r in cat_grp.head(10).iterrows()
        ]

        # Recent 6 transactions
        recent_tx = []
        for _, r in df.sort_values("Tx_DateTime", ascending=False).head(8).iterrows():
            recent_tx.append({
                "tx_id": r["Tx_ID"],
                "date": str(r["Tx_Date"].date()),
                "category": r["Category_Clean"],
                "subcategory": r["Subcategory_Clean"],
                "note": r["Note_Clean"],
                "mode": r["Mode_Clean"],
                "amount_inr": round(float(r["Amount"]), 2),
                "scope": r["Payment_Scope"],
            })

        # Default 30-day zero-balance preview (₹25,000 starting buffer benchmark)
        zbd_preview = predict_zero_balance_day(
            df_transactions=df,
            current_balance=25000.0,
            as_of_date=as_of,
            horizon_days=30,
            active_recurring_override=self.get_active_recurring_override(as_of),
        )

        # Validation summaries from reports
        val_summaries = {}
        for k, fname in [
            ("nudge", "nudge_validation_report.json"),
            ("zero_balance", "zero_balance_validation_report.json"),
            ("what_if", "what_if_validation_report.json"),
        ]:
            p = PREDICTIONS_DIR / fname
            if p.exists():
                val_summaries[k] = json.loads(p.read_text(encoding="utf-8"))

        return _json_clean({
            "as_of_date": as_of,
            "date_bounds": {
                "min_date": str(self.active_df["Tx_Date"].min().date()),
                "max_date": str(self.active_df["Tx_Date"].max().date()),
            },
            "audit": sigs["audit"],
            "scope_totals": sigs["payment_mode_summaries"]["scope_totals_to_date"],
            "forecasts": sigs["forecasts"],
            "historical_baselines": {
                k: v for k, v in (sigs["historical_baselines"] or {}).items() if k != "categories"
            },
            "clustering": sigs["clustering"],
            "payment_modes": sigs["payment_mode_summaries"]["household_consumption_all_time"],
            "payment_modes_90d": sigs["payment_mode_summaries"]["household_consumption_last_90d"],
            "monthly_series": monthly_series,
            "top_categories": top_categories,
            "recent_transactions": recent_tx,
            "recurring_summary": {
                "active_count": sigs["recurring_payments"]["active_count"],
                "historical_count": sigs["recurring_payments"]["historical_count"],
                "total_active_monthly_equivalent_inr": sigs["recurring_payments"]["total_active_monthly_equivalent_inr"],
                "by_scope": sigs["recurring_payments"]["active_monthly_equivalent_by_scope"],
                "upcoming": sigs["recurring_payments"]["active"][:6],
            },
            "nudges_summary": {
                "total": nudges_res["nudge_count"],
                "by_priority": nudges_res["summary"]["by_priority"],
                "top_nudges": nudges_res["nudges"][:5],
            },
            "zbd_preview": {
                "starting_balance_inr": zbd_preview["current_balance_inr"],
                "risk_level": zbd_preview["risk_level"],
                "zero_balance_day": zbd_preview["zero_balance_day"],
                "days_of_runway": zbd_preview["days_of_runway"],
                "min_projected_balance_inr": zbd_preview["min_projected_balance_inr"],
                "ending_balance_inr": zbd_preview["ending_balance_inr"],
                "status_message": zbd_preview["status_message"],
            },
            "models": self.model_status,
            "validation_highlights": {
                "classifier_accuracy": self.model_status.get("expense_classifier", {}).get("accuracy"),
                "classifier_weighted_f1": self.model_status.get("expense_classifier", {}).get("weighted_f1"),
                "weekly_median_7_mae": self.models.get("weekly_forecasting", {}).get("final_test_metrics", {}).get("rolling_median_7_MAE"),
                "monthly_naive_mae": self.models.get("monthly_forecasting", {}).get("evaluation_metrics", {}).get("MAE"),
                "monthly_cluster_silhouette": self.models.get("monthly_clustering", {}).get("metadata", {}).get("test_silhouette"),
                "weekly_cluster_silhouette": self.models.get("weekly_clustering", {}).get("metadata", {}).get("test_silhouette"),
                "nudge_precision": val_summaries.get("nudge", {}).get("validation_results", {}).get("chronological_historical_backtest", {}).get("observable_upcoming_recurring_alerts", {}).get("out_of_time_precision"),
                "zbd_protocol_a_f1": val_summaries.get("zero_balance", {}).get("validation_results", {}).get("out_of_time_historical_backtest", {}).get("protocol_a_household_consumption_only", {}).get("event_f1"),
            },
        })

    def get_transactions(
        self,
        search: str = "",
        scope: str = "all",
        category: str = "all",
        mode: str = "all",
        start_date: str | None = None,
        end_date: str | None = None,
        page: int = 1,
        page_size: int = 25,
    ) -> dict[str, Any]:
        df = self.active_df.copy()
        if start_date:
            s_ts = pd.to_datetime(start_date, errors="coerce")
            if pd.notna(s_ts):
                df = df[df["Tx_Date"] >= s_ts.normalize()]
        if end_date:
            e_ts = pd.to_datetime(end_date, errors="coerce")
            if pd.notna(e_ts):
                df = df[df["Tx_Date"] <= e_ts.normalize()]
        if scope and scope != "all":
            df = df[df["Payment_Scope"] == scope]
        if category and category != "all":
            df = df[df["Category_Clean"] == category]
        if mode and mode != "all":
            df = df[df["Mode_Clean"] == mode]
        if search.strip():
            q = search.strip().lower()
            mask = (
                df["Note_Clean"].str.lower().str.contains(q, regex=False)
                | df["Category_Clean"].str.lower().str.contains(q, regex=False)
                | df["Subcategory_Clean"].str.lower().str.contains(q, regex=False)
                | df["Mode_Clean"].str.lower().str.contains(q, regex=False)
            )
            df = df[mask]

        df = df.sort_values(["Tx_DateTime", "Tx_ID"], ascending=[False, False])
        total = int(len(df))
        page = max(1, page)
        page_size = max(5, min(100, page_size))
        start_idx = (page - 1) * page_size
        slice_df = df.iloc[start_idx : start_idx + page_size]

        items = [
            {
                "tx_id": r["Tx_ID"],
                "date": str(r["Tx_Date"].date()),
                "category": r["Category_Clean"],
                "subcategory": r["Subcategory_Clean"],
                "note": r["Note_Clean"],
                "mode": r["Mode_Clean"],
                "amount_inr": round(float(r["Amount"]), 2),
                "type": r["Type_Clean"],
                "scope": r["Payment_Scope"],
            }
            for _, r in slice_df.iterrows()
        ]

        return _json_clean({
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": max(1, math.ceil(total / page_size)),
            "filtered_total_inr": round(float(df["Amount"].sum()), 2) if total > 0 else 0.0,
            "items": items,
            "facets": {
                "scopes": sorted(self.active_df["Payment_Scope"].unique().tolist()),
                "categories": sorted(self.active_df["Category_Clean"].unique().tolist()),
                "modes": sorted(self.active_df["Mode_Clean"].unique().tolist()),
                "min_date": str(self.active_df["Tx_Date"].min().date()),
                "max_date": str(self.active_df["Tx_Date"].max().date()),
            },
        })

    def classify_transactions(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        clf = self.models.get("expense_classifier")
        if clf is None:
            raise RuntimeError("Expense classifier model is unavailable.")
        meta = self.models.get("expense_classifier_meta", {})

        rows = []
        for rec in records:
            dt = pd.to_datetime(rec.get("date"), errors="coerce")
            if pd.isna(dt):
                dow = int(rec.get("day_of_week", 2))
                month = int(rec.get("month", 9))
            else:
                dow = int(dt.dayofweek)
                month = int(dt.month)
            rows.append({
                "Note": str(rec.get("note") or "No Note").strip(),
                "Amount": float(rec.get("amount", 0.0)),
                "Mode": str(rec.get("mode") or "Cash").strip(),
                "DayOfWeek": dow,
                "Month": month,
            })

        x_df = pd.DataFrame(rows)
        preds = clf.predict(x_df)
        margins = clf.decision_function(x_df)
        classes = list(clf.classes_)

        results = []
        for i, pred in enumerate(preds):
            row_scores = np.asarray(margins[i], dtype=float)
            # Softmax over LinearSVC margins purely as a relative margin rank indicator
            shifted = row_scores - np.max(row_scores)
            exps = np.exp(shifted)
            rel_weights = exps / np.sum(exps)
            top_idx = np.argsort(row_scores)[::-1][:4]
            top_candidates = [
                {
                    "category": str(classes[idx]),
                    "decision_margin": round(float(row_scores[idx]), 4),
                    "relative_score_pct": round(float(rel_weights[idx] * 100.0), 1),
                }
                for idx in top_idx
            ]
            results.append({
                "input": rows[i],
                "predicted_category": str(pred),
                "top_candidates": top_candidates,
            })

        return _json_clean({
            "model_name": meta.get("model_name", "Linear SVM with Word and Character TF-IDF"),
            "accuracy": meta.get("accuracy"),
            "weighted_f1": meta.get("weighted_f1"),
            "disclaimer": "Relative margin scores reflect LinearSVC hyperplane distances, not calibrated probabilities.",
            "predictions": results,
        })

    def record_feedback(self, payload: dict[str, Any]) -> dict[str, Any]:
        FEEDBACK_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        file_exists = FEEDBACK_CSV_PATH.exists()
        fieldnames = [
            "Note", "Amount", "Mode", "DayOfWeek", "Month",
            "Predicted_Category", "Corrected_Category", "Source", "Verified",
        ]
        row = {
            "Note": str(payload.get("note", "")).strip(),
            "Amount": payload.get("amount", ""),
            "Mode": str(payload.get("mode", "Cash")).strip(),
            "DayOfWeek": payload.get("day_of_week", ""),
            "Month": payload.get("month", ""),
            "Predicted_Category": str(payload.get("predicted_category", "")).strip(),
            "Corrected_Category": str(payload.get("corrected_category", "")).strip(),
            "Source": "user_feedback",
            "Verified": False,
        }
        with open(FEEDBACK_CSV_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        return {"status": "saved", "saved_row": row, "feedback_file": str(FEEDBACK_CSV_PATH.name)}

    def import_csv(self, csv_text: str, activate: bool = True) -> dict[str, Any]:
        df_raw = pd.read_csv(io.StringIO(csv_text))
        required = {"Date", "Amount"}
        missing = required - set(df_raw.columns)
        if missing:
            raise ValueError(f"CSV is missing required column(s): {', '.join(sorted(missing))}")

        dt_parsed = pd.to_datetime(df_raw["Date"], format="mixed", dayfirst=True, errors="coerce")
        df = df_raw.copy()
        df["Tx_DateTime"] = dt_parsed
        df["Tx_Date"] = dt_parsed.dt.normalize()
        df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")

        exact_dups = int(df.duplicated().sum())
        df = df.drop_duplicates().copy()

        for col, clean_col, default_val in [
            ("Category", "Category_Clean", "Unknown"),
            ("Subcategory", "Subcategory_Clean", "Unknown"),
            ("Note", "Note_Clean", "No Note"),
            ("Mode", "Mode_Clean", "Unknown"),
            ("Income/Expense", "Type_Clean", "Expense"),
        ]:
            src = df[col] if col in df.columns else pd.Series(default_val, index=df.index)
            df[clean_col] = src.fillna(default_val).astype(str).str.strip()

        valid_mask = df["Tx_Date"].notna() & df["Amount"].notna() & (df["Amount"] > 0)
        dropped = int((~valid_mask).sum())
        df = df.loc[valid_mask].copy()
        if len(df) == 0:
            raise ValueError("No valid positive-amount transactions with valid dates found in CSV.")

        # Auto-classify rows whose Category is Unknown/empty if classifier is available
        auto_classified = 0
        clf = self.models.get("expense_classifier")
        if clf is not None:
            unknown_mask = (df["Type_Clean"] == "Expense") & (
                df["Category_Clean"].isin(["", "Unknown", "nan", "None"])
            )
            if unknown_mask.any():
                sub_x = pd.DataFrame({
                    "Note": df.loc[unknown_mask, "Note_Clean"],
                    "Amount": df.loc[unknown_mask, "Amount"].astype(float),
                    "Mode": df.loc[unknown_mask, "Mode_Clean"],
                    "DayOfWeek": df.loc[unknown_mask, "Tx_Date"].dt.dayofweek,
                    "Month": df.loc[unknown_mask, "Tx_Date"].dt.month,
                })
                df.loc[unknown_mask, "Category_Clean"] = clf.predict(sub_x)
                auto_classified = int(unknown_mask.sum())

        from src.nudge.nudge_generator import FINANCIAL_EXPENSE_CATEGORIES, FINANCIAL_EXPENSE_NOTES
        is_inc = df["Type_Clean"] == "Income"
        is_fin = (df["Type_Clean"] == "Transfer-Out") | (
            (df["Type_Clean"] == "Expense")
            & (
                df["Category_Clean"].isin(FINANCIAL_EXPENSE_CATEGORIES)
                | df["Note_Clean"].str.lower().isin(FINANCIAL_EXPENSE_NOTES)
            )
        )
        df["Payment_Scope"] = np.select(
            [is_inc, is_fin],
            ["Income", "Financial Commitment / Transfer"],
            default="Household Consumption",
        )
        df = df.sort_values(["Tx_DateTime", "Category_Clean", "Amount"]).reset_index(drop=True)
        df["Tx_ID"] = [f"TX_{i:05d}" for i in range(1, len(df) + 1)]

        audit = {
            "raw_rows": int(len(df_raw)),
            "exact_duplicates_removed": exact_dups,
            "invalid_rows_dropped": dropped,
            "auto_classified_rows": auto_classified,
            "clean_rows": int(len(df)),
            "min_date": str(df["Tx_Date"].min().date()),
            "max_date": str(df["Tx_Date"].max().date()),
        }
        if activate:
            self.active_df = df
            self.active_audit = audit
            self.dataset_source = "user_uploaded_csv"
            self.dataset_version += 1
            self.canceled_merchants.clear()
            self.dismissed_nudge_ids.clear()
            self._invalidate_caches()

        return _json_clean({"activated": activate, "audit": audit})

    def add_transaction(self, payload: dict[str, Any]) -> dict[str, Any]:
        dt_parsed = pd.to_datetime(payload.get("date"), format="mixed", dayfirst=True, errors="coerce")
        if pd.isna(dt_parsed):
            raise ValueError("Invalid transaction date.")
        amt = float(payload.get("amount", 0.0))
        if not np.isfinite(amt) or amt <= 0:
            raise ValueError("Transaction amount must be a positive number.")

        type_clean = str(payload.get("type") or "Expense").strip()
        cat_clean = str(payload.get("category") or "Other").strip() or "Other"
        sub_clean = str(payload.get("subcategory") or "Unknown").strip() or "Unknown"
        note_clean = str(payload.get("note") or "No Note").strip() or "No Note"
        mode_clean = str(payload.get("mode") or "Cash").strip() or "Cash"

        from src.nudge.nudge_generator import FINANCIAL_EXPENSE_CATEGORIES, FINANCIAL_EXPENSE_NOTES
        if type_clean == "Income":
            scope = "Income"
        elif type_clean == "Transfer-Out" or (
            type_clean == "Expense"
            and (cat_clean in FINANCIAL_EXPENSE_CATEGORIES or note_clean.lower() in FINANCIAL_EXPENSE_NOTES)
        ):
            scope = "Financial Commitment / Transfer"
        else:
            scope = "Household Consumption"

        tx_id = f"TX_USER_{len(self.active_df) + 1:05d}"
        new_row = {
            "Date": dt_parsed.strftime("%d/%m/%Y"),
            "Mode": mode_clean,
            "Category": cat_clean,
            "Subcategory": sub_clean,
            "Note": note_clean,
            "Amount": round(amt, 2),
            "Income/Expense": type_clean,
            "Currency": "INR",
            "Tx_DateTime": dt_parsed,
            "Tx_Date": dt_parsed.normalize(),
            "Category_Clean": cat_clean,
            "Subcategory_Clean": sub_clean,
            "Note_Clean": note_clean,
            "Mode_Clean": mode_clean,
            "Type_Clean": type_clean,
            "Payment_Scope": scope,
            "Tx_ID": tx_id,
        }
        self.active_df = pd.concat([self.active_df, pd.DataFrame([new_row])], ignore_index=True)
        self.active_audit["clean_rows"] = int(len(self.active_df))
        self.active_audit["min_date"] = str(self.active_df["Tx_Date"].min().date())
        self.active_audit["max_date"] = str(self.active_df["Tx_Date"].max().date())
        self.dataset_version += 1
        self._invalidate_caches()
        return _json_clean({
            "status": "added",
            "tx_id": tx_id,
            "date": str(dt_parsed.normalize().date()),
            "category": cat_clean,
            "scope": scope,
            "amount_inr": round(amt, 2),
        })

    def reset_dataset(self) -> dict[str, Any]:
        self.active_df = self.base_df.copy()
        self.active_audit = dict(self.base_audit)
        self.dataset_source = "default_household_ledger"
        self.dataset_version += 1
        self.canceled_merchants.clear()
        self.dismissed_nudge_ids.clear()
        self._invalidate_caches()
        return _json_clean({"status": "reset", "audit": self.active_audit})

    def review_anomaly(self, tx_id: str, status: str) -> dict[str, Any]:
        allowed = {
            "Unusual & Legitimate",
            "Expected Recurring",
            "Possible Data Error",
            "Needs Investigation",
        }
        if status not in allowed:
            raise ValueError(f"Unsupported review status: {status}")
        self.anomaly_reviews[str(tx_id)] = status
        FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
        ANOMALY_REVIEWS_PATH.write_text(
            json.dumps(self.anomaly_reviews, indent=2), encoding="utf-8"
        )
        return _json_clean({"tx_id": tx_id, "review_status": status, "reviews": self.anomaly_reviews})

    def toggle_canceled_merchant(self, merchant_key: str) -> dict[str, Any]:
        key = str(merchant_key)
        if key in self.canceled_merchants:
            self.canceled_merchants.remove(key)
            canceled = False
        else:
            self.canceled_merchants.add(key)
            canceled = True
        self._signals_cache.clear()
        return _json_clean({
            "merchant_key": key,
            "is_canceled": canceled,
            "canceled_merchants": sorted(self.canceled_merchants),
        })

    def dismiss_nudge(self, nudge_id: str) -> dict[str, Any]:
        self.dismissed_nudge_ids.add(str(nudge_id))
        return _json_clean({
            "dismissed_id": nudge_id,
            "dismissed_count": len(self.dismissed_nudge_ids),
        })

    def reset_dismissed_nudges(self) -> dict[str, Any]:
        self.dismissed_nudge_ids.clear()
        return _json_clean({"dismissed_count": 0})

    def get_forecasts(self, as_of_date: str | None = None, horizon_months: int = 3) -> dict[str, Any]:
        as_of = self.resolve_as_of_date(as_of_date)
        as_of_ts = pd.Timestamp(as_of).normalize()
        sigs = self.get_signals(as_of)
        cons = self.active_df[
            (self.active_df["Tx_Date"] <= as_of_ts)
            & (self.active_df["Payment_Scope"] == "Household Consumption")
        ].copy()

        cons["Month_Period"] = cons["Tx_Date"].dt.to_period("M")
        cons["Week_Period"] = cons["Tx_Date"].dt.to_period("W-SUN")

        cur_m = as_of_ts.to_period("M")
        m_complete = as_of_ts.day == as_of_ts.days_in_month
        all_m = pd.period_range(cons["Month_Period"].min(), cur_m, freq="M")
        m_series = cons.groupby("Month_Period")["Amount"].sum().reindex(all_m, fill_value=0.0)
        m_completed = m_series if m_complete else m_series.iloc[:-1]

        # Monthly actual vs 1-step-ahead naive backtest + future horizon
        monthly_points = []
        for idx, (m_p, val) in enumerate(m_completed.tail(18).items()):
            prev_idx = m_completed.index.get_loc(m_p) - 1
            naive_pred = float(m_completed.iloc[prev_idx]) if prev_idx >= 0 else None
            monthly_points.append({
                "period": str(m_p),
                "actual_inr": round(float(val), 2),
                "naive_forecast_inr": round(naive_pred, 2) if naive_pred is not None else None,
                "is_future": False,
            })

        if len(m_completed) >= 1:
            fc_m = forecast_monthly_spending(m_completed, periods=max(1, min(6, horizon_months)))
            for m_p, row in fc_m.iterrows():
                monthly_points.append({
                    "period": str(m_p),
                    "actual_inr": None,
                    "naive_forecast_inr": round(float(row["Forecast_Spending"]), 2),
                    "is_future": True,
                })

        # Weekly series with causal 7-week rolling median
        cur_w = as_of_ts.to_period("W-SUN")
        w_complete = as_of_ts.weekday() == 6
        all_w = pd.period_range(cons["Week_Period"].min(), cur_w, freq="W-SUN")
        w_series = cons.groupby("Week_Period")["Amount"].sum().reindex(all_w, fill_value=0.0)
        w_completed = w_series if w_complete else w_series.iloc[:-1]
        w_roll7 = w_completed.shift(1).rolling(7, min_periods=7).median()

        weekly_points = []
        for w_p in w_completed.tail(26).index:
            weekly_points.append({
                "week": str(w_p),
                "week_label": str(w_p.start_time.date()),
                "actual_inr": round(float(w_completed.loc[w_p]), 2),
                "rolling_median_7_inr": round(float(w_roll7.loc[w_p]), 2) if pd.notna(w_roll7.loc[w_p]) else None,
                "is_future": False,
            })
        if len(w_completed) >= 7:
            next_w_pred = forecast_next_week(w_completed, window=7)
            next_w_p = w_completed.index[-1] + 1
            weekly_points.append({
                "week": str(next_w_p),
                "week_label": str(next_w_p.start_time.date()),
                "actual_inr": None,
                "rolling_median_7_inr": round(float(next_w_pred), 2),
                "is_future": True,
            })

        leaderboard = []
        lb_path = PREDICTIONS_DIR / "weekly_ai_discovery_leaderboard.csv"
        if lb_path.exists():
            lb_df = pd.read_csv(lb_path)
            leaderboard = lb_df.to_dict(orient="records")

        return _json_clean({
            "as_of_date": as_of,
            "summary": sigs["forecasts"],
            "monthly_bundle": self.models.get("monthly_forecasting"),
            "weekly_bundle": self.models.get("weekly_forecasting"),
            "weekly_ai_discovery": self.models.get("weekly_ai_discovery"),
            "weekly_ai_leaderboard": leaderboard,
            "monthly_series": monthly_points,
            "weekly_series": weekly_points,
            "unusual_spending": sigs["unusual_spending"],
            "anomaly_reviews": self.anomaly_reviews,
        })

    def get_analytics_summary(self, as_of_date: str | None = None) -> dict[str, Any]:
        as_of = self.resolve_as_of_date(as_of_date)
        sigs = self.get_signals(as_of)
        cats = sigs.get("historical_baselines", {}).get("categories", {})
        cat_rows = [
            {"category": k, **v}
            for k, v in sorted(cats.items(), key=lambda kv: kv[1]["total_spend_inr"], reverse=True)
        ]
        return _json_clean({
            "as_of_date": as_of,
            "audit": sigs["audit"],
            "baselines": {k: v for k, v in sigs["historical_baselines"].items() if k != "categories"},
            "categories": cat_rows,
            "payment_modes": sigs["payment_mode_summaries"],
            "unusual_spending": sigs["unusual_spending"],
        })

    def get_clusters(self, as_of_date: str | None = None) -> dict[str, Any]:
        as_of = self.resolve_as_of_date(as_of_date)
        as_of_ts = pd.Timestamp(as_of).normalize()
        sigs = self.get_signals(as_of)
        cons = self.active_df[
            (self.active_df["Tx_Date"] <= as_of_ts)
            & (self.active_df["Payment_Scope"] == "Household Consumption")
        ].copy()
        cons["Month_Period"] = cons["Tx_Date"].dt.to_period("M")
        cons["Week_Period"] = cons["Tx_Date"].dt.to_period("W-SUN")

        monthly_points = []
        m_bundle = self.models.get("monthly_clustering")
        if m_bundle is not None and len(cons) > 0:
            m_profiles = sigs["clustering"]["monthly"]["all_cluster_profiles"]
            for m_p, m_sub in cons.groupby("Month_Period"):
                tot = float(m_sub["Amount"].sum())
                cnt = int(len(m_sub))
                avg = tot / cnt if cnt > 0 else 0.0
                wknd = float(m_sub["Tx_Date"].dt.day_of_week.isin([5, 6]).mean()) if cnt > 0 else 0.0
                x_m = pd.DataFrame([{
                    "Total_Spending": np.log1p(tot),
                    "Transaction_Count": np.log1p(cnt),
                    "Average_Transaction": np.log1p(avg),
                    "Weekend_Ratio": wknd,
                }])[m_bundle["feature_names"]]
                cid = int(m_bundle["model"].predict(m_bundle["scaler"].transform(x_m))[0])
                monthly_points.append({
                    "month": str(m_p),
                    "total_spending_inr": round(tot, 2),
                    "tx_count": cnt,
                    "avg_tx_inr": round(avg, 2),
                    "weekend_ratio": round(wknd, 3),
                    "cluster_id": cid,
                    "cluster_label": m_profiles[cid]["label"],
                })

        weekly_points = []
        w_bundle = self.models.get("weekly_clustering")
        if w_bundle is not None and len(cons) > 0:
            w_profiles = sigs["clustering"]["weekly"]["all_cluster_profiles"]
            w_feats = w_bundle["feature_names"]
            for w_p, w_sub in cons.groupby("Week_Period"):
                tot = float(w_sub["Amount"].sum())
                cat_sums = w_sub.groupby("Category_Clean")["Amount"].sum()
                shares = {c: (float(cat_sums.get(c, 0.0)) / tot if tot > 0 else 0.0) for c in w_feats}
                x_w = pd.DataFrame([shares])[w_feats]
                cid = int(w_bundle["model"].predict(w_bundle["scaler"].transform(x_w))[0])
                top_cat = cat_sums.idxmax() if len(cat_sums) > 0 else "Other"
                weekly_points.append({
                    "week": str(w_p),
                    "week_start": str(w_p.start_time.date()),
                    "total_spending_inr": round(tot, 2),
                    "tx_count": int(len(w_sub)),
                    "top_category": str(top_cat),
                    "cluster_id": cid,
                    "cluster_label": w_profiles[cid]["label"],
                })

        return _json_clean({
            "as_of_date": as_of,
            "summary": sigs["clustering"],
            "monthly_metadata": m_bundle.get("metadata") if m_bundle else None,
            "weekly_metadata": w_bundle.get("metadata") if w_bundle else None,
            "monthly_points": sorted(monthly_points, key=lambda x: x["month"]),
            "weekly_points": sorted(weekly_points, key=lambda x: x["week_start"])[-24:],
        })

    def predict_monthly_cluster(self, total_spending_inr: float, tx_count: int, weekend_ratio: float) -> dict[str, Any]:
        m_bundle = self.models.get("monthly_clustering")
        if m_bundle is None:
            raise RuntimeError("Monthly clustering model is unavailable.")
        avg_tx = total_spending_inr / max(tx_count, 1)
        x_m = pd.DataFrame([{
            "Total_Spending": np.log1p(max(0.0, total_spending_inr)),
            "Transaction_Count": np.log1p(max(0, tx_count)),
            "Average_Transaction": np.log1p(max(0.0, avg_tx)),
            "Weekend_Ratio": float(np.clip(weekend_ratio, 0.0, 1.0)),
        }])[m_bundle["feature_names"]]
        cid = int(m_bundle["model"].predict(m_bundle["scaler"].transform(x_m))[0])
        from src.nudge.nudge_generator import _derive_monthly_cluster_profiles
        profiles = _derive_monthly_cluster_profiles(m_bundle)
        return _json_clean({
            "cluster_id": cid,
            "cluster_label": profiles[cid]["label"],
            "profile": profiles[cid],
            "computed_avg_tx_inr": round(avg_tx, 2),
        })

    def get_recurring(self, as_of_date: str | None = None, status_filter: str = "all") -> dict[str, Any]:
        as_of = self.resolve_as_of_date(as_of_date)
        rec_df = self.get_recurring_df(as_of)
        if len(rec_df) == 0:
            return {"as_of_date": as_of, "counts": {}, "items": []}

        sub = rec_df.copy()
        if status_filter == "active":
            sub = sub[sub["Status"] == "Active"]
        elif status_filter == "historical":
            sub = sub[sub["Status"] == "Likely Stopped / Historical"]
        elif status_filter == "recurring":
            sub = sub[sub["Is_Recurring"]]

        items = []
        for _, r in sub.head(120).iterrows():
            m_key = r["Merchant_Key"]
            is_canceled = m_key in self.canceled_merchants
            items.append({
                "merchant_key": m_key,
                "merchant_name": r["Merchant_Name"],
                "scope": r["Payment_Scope"],
                "category": r["Category"],
                "subcategory": r["Subcategory"],
                "primary_mode": r["Primary_Mode"],
                "tx_count": int(r["Tx_Count"]),
                "unique_date_count": int(r["Unique_Date_Count"]),
                "first_payment_date": str(pd.Timestamp(r["First_Payment_Date"]).date()),
                "last_payment_date": str(pd.Timestamp(r["Last_Payment_Date"]).date()),
                "frequency": r["Detected_Frequency"],
                "amount_median_inr": r["Amount_Median"],
                "amount_band": r["Amount_Band"],
                "cadence_fit_ratio": r["Cadence_Fit_Ratio"],
                "calendar_alignment": r["Calendar_Alignment"],
                "evidence_score": r["Evidence_Score"],
                "evidence_label": r["Evidence_Label"],
                "is_recurring": bool(r["Is_Recurring"]),
                "status": "Canceled (Session)" if is_canceled else r["Status"],
                "is_canceled": is_canceled,
                "schedule_source": "Estimated",
                "expected_next_date": str(pd.Timestamp(r["Expected_Next_Date"]).date()) if pd.notna(r["Expected_Next_Date"]) else None,
                "expected_next_amount_inr": r["Expected_Next_Amount"],
                "monthly_equivalent_inr": r["Monthly_Equivalent_INR"],
                "days_until_next": int(r["Days_Until_Next"]) if pd.notna(r["Days_Until_Next"]) else None,
                "explanation": r["Explanation"],
            })

        active_non_canceled = rec_df[
            (rec_df["Status"] == "Active") & (~rec_df["Merchant_Key"].isin(self.canceled_merchants))
        ]
        active_consumption_monthly = round(
            float(
                active_non_canceled.loc[
                    active_non_canceled["Payment_Scope"] == "Household Consumption",
                    "Monthly_Equivalent_INR",
                ].sum()
            ),
            2,
        )
        active_commitments_monthly = round(
            float(
                active_non_canceled.loc[
                    active_non_canceled["Payment_Scope"] == "Financial Commitment / Transfer",
                    "Monthly_Equivalent_INR",
                ].sum()
            ),
            2,
        )

        return _json_clean({
            "as_of_date": as_of,
            "counts": {
                "total_merchants_evaluated": int(len(rec_df)),
                "active": int(len(active_non_canceled)),
                "historical": int((rec_df["Status"] == "Likely Stopped / Historical").sum()),
                "weak": int((rec_df["Status"] == "Weak / Unconfirmed").sum()),
                "canceled_count": int(len(self.canceled_merchants)),
                "active_monthly_equivalent_inr": round(active_consumption_monthly + active_commitments_monthly, 2),
                "active_consumption_monthly_inr": active_consumption_monthly,
                "active_commitments_monthly_inr": active_commitments_monthly,
            },
            "canceled_merchants": sorted(self.canceled_merchants),
            "items": items,
        })

    def get_nudges(
        self,
        as_of_date: str | None = None,
        min_evidence: str = "Weak",
        monthly_budget_inr: float | None = None,
    ) -> dict[str, Any]:
        as_of = self.resolve_as_of_date(as_of_date)
        sigs = self.get_signals(as_of)
        prefs: dict[str, Any] = {"min_evidence_strength": min_evidence}
        if monthly_budget_inr is not None and monthly_budget_inr > 0:
            prefs["monthly_budget_inr"] = float(monthly_budget_inr)
        res = generate_nudges(sigs, as_of_date=as_of, user_preferences=prefs)
        if self.dismissed_nudge_ids:
            visible = [n for n in res["nudges"] if n.get("nudge_id") not in self.dismissed_nudge_ids]
            res["nudges"] = visible
            res["nudge_count"] = len(visible)
        res["dismissed_count"] = len(self.dismissed_nudge_ids)
        return _json_clean(res)

    def run_zero_balance(self, payload: dict[str, Any]) -> dict[str, Any]:
        as_of = self.resolve_as_of_date(payload.get("as_of_date"))
        use_detected = bool(payload.get("use_detected_recurring_bills", True))
        rec_override = self.get_active_recurring_override(as_of) if use_detected else None
        res = predict_zero_balance_day(
            df_transactions=self.active_df,
            current_balance=float(payload.get("current_balance", 15000.0)),
            as_of_date=as_of,
            horizon_days=int(payload.get("horizon_days", 45)),
            allocation_method=str(payload.get("allocation_method", "uniform")),
            include_financial_commitments=bool(payload.get("include_financial_commitments", True)),
            use_historical_income_if_none=bool(payload.get("use_historical_income_if_none", True)),
            use_detected_recurring_bills=use_detected,
            expected_income_schedule=payload.get("expected_income_schedule"),
            upcoming_bills=payload.get("upcoming_bills"),
            weekly_spend_override=payload.get("weekly_spend_override"),
            active_recurring_override=rec_override,
            low_balance_buffer=float(payload.get("low_balance_buffer", 5000.0)),
        )
        return _json_clean(res)

    def get_what_if_baselines(self, as_of_date: str | None = None) -> dict[str, Any]:
        as_of = self.resolve_as_of_date(as_of_date)
        sigs = self.get_signals(as_of)
        weekly_base = float(sigs["forecasts"]["weekly"]["forecast_next_week_inr"] or 2500.0)
        cat_base = compute_causal_category_baselines(
            df_transactions=self.active_df,
            as_of_date=as_of,
            variable_weekly_base_inr=weekly_base,
        )
        active_merchants = [
            {
                "merchant_key": r["Merchant_Key"],
                "merchant_name": r["Merchant_Name"],
                "scope": r["Payment_Scope"],
                "frequency": r["Detected_Frequency"],
                "amount_inr": r["Expected_Next_Amount"],
                "next_date": r["Expected_Next_Date"],
            }
            for r in sigs["recurring_payments"]["active"]
        ]
        return _json_clean({
            "as_of_date": as_of,
            "variable_weekly_base_inr": weekly_base,
            "category_baselines": cat_base,
            "active_recurring": active_merchants,
        })

    def run_what_if(self, payload: dict[str, Any]) -> dict[str, Any]:
        as_of = self.resolve_as_of_date(payload.get("as_of_date"))
        current_balance = float(payload.get("current_balance", 5000.0))
        horizon_days = int(payload.get("horizon_days", 45))
        include_fin = bool(payload.get("include_financial_commitments", True))
        low_buf = float(payload.get("low_balance_buffer", 5000.0))
        rec_override = self.get_active_recurring_override(as_of)

        user_spec = {
            "scenario_name": str(payload.get("scenario_name") or "Custom Plan"),
            "category_pct_adjustments": payload.get("category_pct_adjustments") or None,
            "overall_weekly_pct_adjustment": payload.get("overall_weekly_pct_adjustment"),
            "paused_recurring_merchants": payload.get("paused_recurring_merchants") or None,
            "extra_bill_events": payload.get("extra_bill_events") or None,
            "extra_income_events": payload.get("extra_income_events") or None,
            "income_pct_adjustment": payload.get("income_pct_adjustment"),
            "income_amount_adjustment": payload.get("income_amount_adjustment"),
            "balance_delta_inr": float(payload.get("balance_delta_inr", 0.0)),
            "modified_include_financial_commitments": payload.get("modified_include_financial_commitments"),
        }

        specs = [
            user_spec,
            {"scenario_name": "20% Overall Variable Cut", "overall_weekly_pct_adjustment": -20.0},
            {"scenario_name": "Pause Financial Commitments", "modified_include_financial_commitments": False},
            {"scenario_name": "Emergency ₹5,000 Buffer Top-Up", "balance_delta_inr": 5000.0},
        ]

        comp = compare_what_if_scenarios(
            df_transactions=self.active_df,
            current_balance=current_balance,
            scenario_specs=specs,
            as_of_date=as_of,
            horizon_days=horizon_days,
            include_financial_commitments=include_fin,
            active_recurring_override=rec_override,
            low_balance_buffer=low_buf,
            include_full_trajectories=False,
        )
        return _json_clean(comp)

    def solve_what_if_goal(self, payload: dict[str, Any]) -> dict[str, Any]:
        as_of = self.resolve_as_of_date(payload.get("as_of_date"))
        rec_override = self.get_active_recurring_override(as_of)
        sol = solve_required_weekly_cut_to_avoid_zero(
            df_transactions=self.active_df,
            current_balance=float(payload.get("current_balance", 5000.0)),
            target_min_balance_inr=float(payload.get("target_min_balance_inr", 0.0)),
            as_of_date=as_of,
            horizon_days=int(payload.get("horizon_days", 45)),
            include_financial_commitments=bool(payload.get("include_financial_commitments", True)),
            active_recurring_override=rec_override,
            low_balance_buffer=float(payload.get("low_balance_buffer", 5000.0)),
        )
        return _json_clean(sol)
