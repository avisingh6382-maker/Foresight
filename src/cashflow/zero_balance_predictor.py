"""ForeSight — Zero-Balance Day Prediction Engine (Feature 9).

Deterministic daily cash-flow simulation engine:
    B_d = B_{d-1} + I_d - E_d

Design guarantees:
- Strictly causal `as_of_date` slicing (zero future leakage).
- Evidence-based `uniform` default daily allocation (lowest out-of-time MAE across
  19 historical 30-day windows), with optional causal day-of-week weighting.
- Zero double-counting between the 7-week rolling median household consumption
  forecast and scheduled recurring household bills.
- Explicit scope separation between Household Consumption and Financial
  Commitments / Transfers (`include_financial_commitments` toggle).
- Clear provenance tags distinguishing `user_confirmed` vs. `historical_estimate`
  cash flows and honest safe-horizon messaging.
"""

from __future__ import annotations

from collections import defaultdict
import inspect
from typing import Any

import numpy as np
import pandas as pd

from src.forecasting.weekly_forecasting import forecast_next_week
from src.nudge.nudge_generator import build_unified_signals, load_verified_transactions
from src.recurring.recurring_detector import MONTHLY_MULTIPLIER, detect_recurring_payments

SAFE_HORIZON_MESSAGE = "No Zero-Balance Day is projected within this forecast period."
DEFAULT_ALLOCATION_METHOD = "uniform"
DEFAULT_LOW_BALANCE_BUFFER_INR = 5000.0
P99_CAP_INR = 5000.0
DAYS_PER_MONTH = 30.4375
DAY_NAMES = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}


def compute_causal_daily_weights(
    cons_history: pd.DataFrame,
    as_of_date: str | pd.Timestamp,
    method: str = DEFAULT_ALLOCATION_METHOD,
    cap_inr: float = P99_CAP_INR,
    shrinkage_alpha: float = 0.5,
) -> dict[str, Any]:
    """Estimate daily spending allocation weights strictly from Household Consumption
    on or before `as_of_date` (zero future leakage).
    """
    as_of_ts = pd.Timestamp(as_of_date).normalize()
    hist = cons_history[cons_history["Tx_Date"] <= as_of_ts].copy()
    uniform_dow = {d: 1.0 / 7.0 for d in range(7)}
    neutral_mp = {"early": 1.0, "mid": 1.0, "late": 1.0}

    if len(hist) == 0 or method == "uniform":
        return {
            "method": "uniform",
            "dow_weights": uniform_dow,
            "month_part_multipliers": neutral_mp,
            "history_days": int((as_of_ts - hist["Tx_Date"].min()).days + 1) if len(hist) else 0,
        }

    cal_idx = pd.date_range(hist["Tx_Date"].min(), as_of_ts, freq="D")
    if len(cal_idx) < 56:
        return {
            "method": f"{method}_fallback_uniform",
            "dow_weights": uniform_dow,
            "month_part_multipliers": neutral_mp,
            "history_days": len(cal_idx),
        }

    hist["Amount_Capped"] = hist["Amount"].clip(upper=cap_inr)
    daily_capped = hist.groupby("Tx_Date")["Amount_Capped"].sum().reindex(cal_idx, fill_value=0.0)

    cal_df = pd.DataFrame({"Date": cal_idx, "Capped_Spend": daily_capped.to_numpy(dtype=float)})
    cal_df["DOW"] = cal_df["Date"].dt.day_of_week
    cal_df["DOM"] = cal_df["Date"].dt.day
    cal_df["Month_Part"] = np.where(
        cal_df["DOM"] <= 10, "early", np.where(cal_df["DOM"] <= 20, "mid", "late")
    )

    dow_means = cal_df.groupby("DOW")["Capped_Spend"].mean().reindex(range(7), fill_value=0.0)
    total_dow_mean = float(dow_means.sum())
    if total_dow_mean <= 0:
        return {
            "method": f"{method}_fallback_uniform",
            "dow_weights": uniform_dow,
            "month_part_multipliers": neutral_mp,
            "history_days": len(cal_idx),
        }

    emp_dow = {int(d): float(dow_means.loc[d] / total_dow_mean) for d in range(7)}

    if method == "capped_dow":
        dow_weights = emp_dow
        mp_mult = neutral_mp
    elif method == "shrunk_dow_50_50":
        dow_weights = {
            d: float(shrinkage_alpha * emp_dow[d] + (1.0 - shrinkage_alpha) * (1.0 / 7.0))
            for d in range(7)
        }
        mp_mult = neutral_mp
    elif method == "capped_dow_x_month_part":
        dow_weights = emp_dow
        overall_mean = float(cal_df["Capped_Spend"].mean())
        mp_means = cal_df.groupby("Month_Part")["Capped_Spend"].mean()
        if overall_mean > 0:
            mp_mult = {
                k: float(mp_means.get(k, overall_mean) / overall_mean)
                for k in ["early", "mid", "late"]
            }
        else:
            mp_mult = neutral_mp
    else:
        raise ValueError(f"Unknown allocation method: {method}")

    w_sum = sum(dow_weights.values())
    dow_weights = {d: float(v / w_sum) for d, v in dow_weights.items()}

    return {
        "method": method,
        "dow_weights": dow_weights,
        "month_part_multipliers": mp_mult,
        "history_days": len(cal_idx),
    }


def project_daily_variable_spend(
    dates: pd.DatetimeIndex,
    weekly_base_inr: float,
    weight_info: dict[str, Any],
) -> np.ndarray:
    """Allocate a weekly variable household consumption budget onto calendar dates."""
    dow_w = weight_info["dow_weights"]
    mp_m = weight_info["month_part_multipliers"]

    dows = dates.day_of_week.to_numpy()
    doms = dates.day.to_numpy()
    out = np.empty(len(dates), dtype=float)
    for i, (dow, dom) in enumerate(zip(dows, doms)):
        mp_key = "early" if dom <= 10 else ("mid" if dom <= 20 else "late")
        out[i] = float(weekly_base_inr) * float(dow_w[int(dow)]) * float(mp_m[mp_key])
    return out


def _advance_date_by_frequency(dt: pd.Timestamp, frequency: str) -> pd.Timestamp:
    """Advance a timestamp by one calendar cycle for a detected recurring frequency."""
    freq_norm = str(frequency or "").strip().lower()
    if freq_norm == "weekly":
        return dt + pd.Timedelta(days=7)
    if freq_norm == "fortnightly":
        return dt + pd.Timedelta(days=14)
    if freq_norm == "monthly":
        return dt + pd.DateOffset(months=1)
    if freq_norm == "quarterly":
        return dt + pd.DateOffset(months=3)
    if freq_norm in {"half-yearly", "half_yearly", "semi-annual"}:
        return dt + pd.DateOffset(months=6)
    if freq_norm in {"annually", "annual", "yearly"}:
        return dt + pd.DateOffset(years=1)
    return dt + pd.Timedelta(days=30)


def _get_active_recurring_as_of(
    df_history: pd.DataFrame,
    as_of_ts: pd.Timestamp,
) -> list[dict[str, Any]]:
    """Extract active recurring payment obligations strictly as of `as_of_ts`."""
    hist = df_history[df_history["Tx_Date"] <= as_of_ts].copy()
    outgoing = hist[hist["Payment_Scope"] != "Income"].copy()
    if len(outgoing) == 0:
        return []

    sig_params = set(inspect.signature(detect_recurring_payments).parameters.keys())
    try:
        kwargs: dict[str, Any] = {}
        if "as_of_date" in sig_params:
            kwargs["as_of_date"] = as_of_ts
        res = detect_recurring_payments(outgoing, **kwargs)

        active_df = None
        if isinstance(res, dict):
            for k in ["active_schedule", "active_df", "detected_df", "all_scored"]:
                if k in res:
                    candidate = res[k]
                    if isinstance(candidate, list):
                        return candidate
                    if isinstance(candidate, pd.DataFrame):
                        active_df = candidate
                        break
        elif isinstance(res, tuple):
            dfs = [x for x in res if isinstance(x, pd.DataFrame)]
            if dfs:
                active_df = dfs[-1]
        elif isinstance(res, pd.DataFrame):
            active_df = res

        if active_df is not None and len(active_df) > 0:
            if "Status" in active_df.columns:
                active_df = active_df[active_df["Status"] == "Active"].copy()
            if "Evidence_Label" in active_df.columns:
                active_df = active_df[active_df["Evidence_Label"].isin(["Strong", "Moderate"])].copy()
            if "Monthly_Equivalent_INR" not in active_df.columns and "Detected_Frequency" in active_df.columns:
                active_df["Monthly_Equivalent_INR"] = (
                    pd.to_numeric(active_df["Expected_Next_Amount"], errors="coerce").fillna(0.0)
                    * active_df["Detected_Frequency"].map(MONTHLY_MULTIPLIER).fillna(0.0)
                ).round(2)
            return active_df.to_dict(orient="records")
        return []
    except Exception:
        signals = build_unified_signals(df_transactions=hist, as_of_date=as_of_ts)
        return list(signals.get("recurring_payments", {}).get("active_schedule", []))


def estimate_historical_income_schedule(
    df_history: pd.DataFrame,
    as_of_date: str | pd.Timestamp,
    horizon_days: int,
    recent_window: int = 3,
    max_recency_gap_days: int = 65,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Estimate future contractual Salary inflows strictly from `Tx_Date <= as_of_date`.

    Irregular inflows (dividends, tax refunds, family transfers) are intentionally
    excluded from auto-estimates so projected balances are not optimistically inflated.
    """
    as_of_ts = pd.Timestamp(as_of_date).normalize()
    start_ts = as_of_ts + pd.Timedelta(days=1)
    end_ts = as_of_ts + pd.Timedelta(days=int(horizon_days))

    inc_hist = df_history[
        (df_history["Tx_Date"] <= as_of_ts) & (df_history["Payment_Scope"] == "Income")
    ].copy()
    sal_hist = inc_hist[
        inc_hist["Category_Clean"].astype(str).str.lower().str.contains("salary", na=False)
    ].sort_values("Tx_Date")

    meta: dict[str, Any] = {
        "salary_observations": int(len(sal_hist)),
        "auto_estimated": False,
        "reason": "",
    }

    if len(sal_hist) < 3:
        meta["reason"] = "Fewer than 3 historical Salary transactions available."
        return [], meta

    last_sal_date = pd.Timestamp(sal_hist["Tx_Date"].max()).normalize()
    days_since_last = int((as_of_ts - last_sal_date).days)
    if days_since_last > max_recency_gap_days:
        meta["reason"] = f"Last Salary was {days_since_last} days before as_of_date (> {max_recency_gap_days}d)."
        return [], meta

    sal_dates = sal_hist["Tx_Date"].drop_duplicates().sort_values()
    days_to_eom = (sal_dates + pd.offsets.MonthEnd(0) - sal_dates).dt.days
    month_end_share = float((days_to_eom <= 1).mean())
    is_month_end_pattern = month_end_share >= 0.60
    median_dom = int(round(float(sal_dates.dt.day.median())))

    recent_sal_amt = round(float(sal_hist.tail(recent_window)["Amount"].median()), 2)

    events: list[dict[str, Any]] = []
    month_starts = pd.date_range(
        start_ts.replace(day=1),
        end_ts.replace(day=1),
        freq="MS",
    )
    for ms in month_starts:
        month_end = (ms + pd.offsets.MonthEnd(0)).normalize()
        if is_month_end_pattern:
            pay_dt = month_end
        else:
            pay_dt = ms.replace(day=min(median_dom, month_end.day)).normalize()

        if start_ts <= pay_dt <= end_ts:
            events.append({
                "date": pay_dt.strftime("%Y-%m-%d"),
                "amount": recent_sal_amt,
                "label": "Estimated Monthly Salary",
                "category": "Salary",
                "source": "historical_estimate",
                "is_estimated": True,
            })

    meta.update({
        "auto_estimated": True,
        "last_salary_date": last_sal_date.strftime("%Y-%m-%d"),
        "days_since_last_salary": days_since_last,
        "month_end_share": round(month_end_share, 3),
        "payday_rule": "month_end" if is_month_end_pattern else f"day_{median_dom}",
        "estimated_salary_amount_inr": recent_sal_amt,
        "events_in_horizon": len(events),
        "reason": "Active recurring Salary pattern detected from verified history.",
    })
    return events, meta


def _expand_recurring_events(
    active_recurring: list[dict[str, Any]],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Expand active recurring obligations across `[start_ts, end_ts]`."""
    scheduled_events: list[dict[str, Any]] = []
    overdue_items: list[dict[str, Any]] = []

    for item in active_recurring:
        merchant = str(item.get("Merchant_Name", "Recurring Payment"))
        scope = str(item.get("Payment_Scope", "Household Consumption"))
        freq = str(item.get("Detected_Frequency", "Monthly"))
        amt = round(float(item.get("Expected_Next_Amount", 0.0)), 2)
        next_dt_raw = item.get("Expected_Next_Date")
        if amt <= 0 or next_dt_raw is None or pd.isna(next_dt_raw):
            continue

        cur_dt = pd.Timestamp(next_dt_raw).normalize()
        if cur_dt < start_ts:
            overdue_items.append({
                "merchant_name": merchant,
                "payment_scope": scope,
                "expected_date": cur_dt.strftime("%Y-%m-%d"),
                "days_overdue_at_as_of": int((start_ts - pd.Timedelta(days=1) - cur_dt).days),
                "amount": amt,
            })
            guard = 0
            while cur_dt < start_ts and guard < 60:
                cur_dt = _advance_date_by_frequency(cur_dt, freq)
                guard += 1

        guard = 0
        while cur_dt <= end_ts and guard < 60:
            scheduled_events.append({
                "date": cur_dt.strftime("%Y-%m-%d"),
                "amount": amt,
                "label": merchant,
                "payment_scope": scope,
                "frequency": freq,
                "source": "historical_estimate",
                "is_estimated": True,
                "evidence_label": str(item.get("Evidence_Label", "Unknown")),
            })
            cur_dt = _advance_date_by_frequency(cur_dt, freq)
            guard += 1

    scheduled_events.sort(key=lambda e: (e["date"], e["label"]))
    return scheduled_events, overdue_items


def _normalize_user_events(
    events: list[dict[str, Any]] | None,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    default_scope: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate and normalize user-confirmed income or bill events."""
    normalized: list[dict[str, Any]] = []
    warnings_out: list[str] = []
    if not events:
        return normalized, warnings_out

    for idx, ev in enumerate(events):
        raw_dt = ev.get("date")
        raw_amt = ev.get("amount")
        dt = pd.to_datetime(raw_dt, errors="coerce")
        try:
            amt = float(raw_amt)
        except (TypeError, ValueError):
            amt = np.nan

        if pd.isna(dt) or not np.isfinite(amt) or amt <= 0:
            warnings_out.append(f"Ignored invalid user event at index {idx}: {ev}")
            continue

        dt_norm = pd.Timestamp(dt).normalize()
        if dt_norm < start_ts or dt_norm > end_ts:
            warnings_out.append(
                f"User event '{ev.get('label', idx)}' on {dt_norm.date()} falls outside "
                f"simulation window [{start_ts.date()}, {end_ts.date()}] and was excluded."
            )
            continue

        normalized.append({
            "date": dt_norm.strftime("%Y-%m-%d"),
            "amount": round(amt, 2),
            "label": str(ev.get("label", "User Event")).strip() or "User Event",
            "payment_scope": str(ev.get("payment_scope", default_scope)),
            "source": "user_confirmed",
            "is_estimated": False,
        })

    normalized.sort(key=lambda e: (e["date"], e["label"]))
    return normalized, warnings_out


def build_cashflow_inputs(
    df_transactions: pd.DataFrame,
    current_balance: float,
    as_of_date: str | pd.Timestamp | None = None,
    horizon_days: int = 30,
    allocation_method: str = DEFAULT_ALLOCATION_METHOD,
    include_financial_commitments: bool = True,
    use_historical_income_if_none: bool = True,
    use_detected_recurring_bills: bool = True,
    expected_income_schedule: list[dict[str, Any]] | None = None,
    upcoming_bills: list[dict[str, Any]] | None = None,
    weekly_spend_override: float | None = None,
    active_recurring_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build standardized, strictly leak-free inputs for the Daily Cash-Flow Simulation Engine."""
    if not np.isfinite(current_balance):
        raise ValueError("`current_balance` must be a finite numeric value.")
    if isinstance(horizon_days, bool) or not isinstance(horizon_days, (int, np.integer)) or int(horizon_days) < 1 or int(horizon_days) > 365:
        raise ValueError("`horizon_days` must be an integer between 1 and 365.")
    horizon_days = int(horizon_days)

    df_tx = df_transactions.copy()
    df_tx["Tx_Date"] = pd.to_datetime(df_tx["Tx_Date"]).dt.normalize()

    if as_of_date is None:
        if len(df_tx) == 0 or df_tx["Tx_Date"].dropna().empty:
            raise ValueError("`as_of_date` is required when `df_transactions` is empty.")
        as_of_ts = pd.Timestamp(df_tx["Tx_Date"].max()).normalize()
    else:
        as_of_ts = pd.Timestamp(as_of_date).normalize()

    start_ts = as_of_ts + pd.Timedelta(days=1)
    end_ts = as_of_ts + pd.Timedelta(days=horizon_days)
    horizon_dates = pd.date_range(start_ts, end_ts, freq="D")

    df_hist = df_tx[df_tx["Tx_Date"] <= as_of_ts].copy()
    cons_hist = df_hist[df_hist["Payment_Scope"] == "Household Consumption"].copy()
    audit_warnings: list[str] = []

    # 1. Weekly Household Consumption Forecast
    if weekly_spend_override is not None:
        if not np.isfinite(weekly_spend_override) or float(weekly_spend_override) < 0:
            raise ValueError("`weekly_spend_override` must be a non-negative finite number.")
        raw_weekly_fc = float(weekly_spend_override)
        weekly_fc_source = "user_override"
        completed_weeks_count = 0
    else:
        weekly_series = cons_hist.set_index("Tx_Date")["Amount"].resample("W-SUN").sum()
        weekly_completed = weekly_series if as_of_ts.day_of_week == 6 else weekly_series.iloc[:-1]
        completed_weeks_count = int(len(weekly_completed))
        if completed_weeks_count >= 7:
            raw_weekly_fc = float(forecast_next_week(weekly_completed, window=7))
            weekly_fc_source = "7_week_rolling_median"
        elif completed_weeks_count >= 1:
            raw_weekly_fc = float(weekly_completed.median())
            weekly_fc_source = f"{completed_weeks_count}_week_median_fallback"
            audit_warnings.append(
                f"Only {completed_weeks_count} completed weeks available (<7); used median fallback."
            )
        else:
            raw_weekly_fc = 0.0
            weekly_fc_source = "no_history_zero"
            audit_warnings.append("No historical Household Consumption available <= as_of_date.")

    # 2. Causal Daily Expense Allocation Weights
    weight_info = compute_causal_daily_weights(cons_hist, as_of_ts, method=allocation_method)

    # 3. Recurring Obligations (Zero Double-Counting & Strict Scope Separation)
    if active_recurring_override is not None:
        active_recurring = list(active_recurring_override)
        recurring_source = "provided_schedule"
    elif use_detected_recurring_bills:
        active_recurring = _get_active_recurring_as_of(df_hist, as_of_ts)
        recurring_source = "detected_as_of_date"
    else:
        active_recurring = []
        recurring_source = "disabled"

    cons_rec_items = [r for r in active_recurring if r.get("Payment_Scope") == "Household Consumption"]
    fin_rec_items = [r for r in active_recurring if r.get("Payment_Scope") == "Financial Commitment / Transfer"]

    cons_rec_monthly_equiv = round(
        sum(float(r.get("Monthly_Equivalent_INR", 0.0)) for r in cons_rec_items), 2
    )
    cons_rec_weekly_equiv = round(cons_rec_monthly_equiv * (7.0 / DAYS_PER_MONTH), 2)
    fin_rec_monthly_equiv = round(
        sum(float(r.get("Monthly_Equivalent_INR", 0.0)) for r in fin_rec_items), 2
    )

    if weekly_spend_override is None and use_detected_recurring_bills:
        variable_weekly_base = round(max(0.0, raw_weekly_fc - cons_rec_weekly_equiv), 2)
        deduction_applied = round(raw_weekly_fc - variable_weekly_base, 2)
    else:
        variable_weekly_base = round(raw_weekly_fc, 2)
        deduction_applied = 0.0

    cons_rec_events, overdue_cons = _expand_recurring_events(cons_rec_items, start_ts, end_ts)
    fin_rec_events_all, overdue_fin = _expand_recurring_events(fin_rec_items, start_ts, end_ts)

    if include_financial_commitments:
        fin_rec_events_active = fin_rec_events_all
        excluded_fin_events: list[dict[str, Any]] = []
    else:
        fin_rec_events_active = []
        excluded_fin_events = fin_rec_events_all

    # 4. User-Confirmed Upcoming Bills
    user_bill_events, bill_warns = _normalize_user_events(
        upcoming_bills, start_ts, end_ts, default_scope="Household Consumption"
    )
    audit_warnings.extend(bill_warns)

    # 5. Income Schedule
    if expected_income_schedule is not None:
        income_events, inc_warns = _normalize_user_events(
            expected_income_schedule, start_ts, end_ts, default_scope="Income"
        )
        audit_warnings.extend(inc_warns)
        income_meta: dict[str, Any] = {
            "mode": "user_confirmed",
            "events_in_horizon": len(income_events),
        }
    elif use_historical_income_if_none:
        income_events, income_meta = estimate_historical_income_schedule(
            df_hist, as_of_ts, horizon_days=horizon_days
        )
        income_meta["mode"] = "historical_estimate" if income_meta["auto_estimated"] else "none"
    else:
        income_events = []
        income_meta = {"mode": "disabled", "events_in_horizon": 0}

    # 6. Pre-compute daily variable household consumption vector
    daily_var_spend = np.round(
        project_daily_variable_spend(horizon_dates, variable_weekly_base, weight_info), 2
    )

    return {
        "as_of_date": as_of_ts.strftime("%Y-%m-%d"),
        "start_date": start_ts.strftime("%Y-%m-%d"),
        "end_date": end_ts.strftime("%Y-%m-%d"),
        "horizon_days": horizon_days,
        "current_balance": round(float(current_balance), 2),
        "include_financial_commitments": bool(include_financial_commitments),
        "weekly_forecast": {
            "raw_weekly_consumption_forecast_inr": round(raw_weekly_fc, 2),
            "active_consumption_recurring_weekly_deduction_inr": deduction_applied,
            "variable_weekly_consumption_base_inr": variable_weekly_base,
            "source": weekly_fc_source,
            "completed_weeks_used": completed_weeks_count,
        },
        "daily_allocation": {
            "method": weight_info["method"],
            "dow_weights": {DAY_NAMES[k]: round(v, 5) for k, v in weight_info["dow_weights"].items()},
            "dow_weights_by_num": weight_info["dow_weights"],
            "month_part_multipliers": weight_info["month_part_multipliers"],
            "history_days": weight_info["history_days"],
            "daily_variable_spend_preview_total_inr": round(float(daily_var_spend.sum()), 2),
        },
        "daily_variable_series": [
            {"date": d.strftime("%Y-%m-%d"), "amount": float(a)}
            for d, a in zip(horizon_dates, daily_var_spend)
        ],
        "income_events": income_events,
        "recurring_household_bill_events": cons_rec_events,
        "recurring_financial_commitment_events": fin_rec_events_active,
        "excluded_financial_commitment_events": excluded_fin_events,
        "user_confirmed_bill_events": user_bill_events,
        "audit": {
            "history_max_tx_date_used": str(df_hist["Tx_Date"].max().date()) if len(df_hist) else None,
            "history_rows_used": int(len(df_hist)),
            "recurring_source": recurring_source,
            "active_consumption_recurring_count": len(cons_rec_items),
            "active_consumption_recurring_monthly_equiv_inr": cons_rec_monthly_equiv,
            "active_financial_commitment_count": len(fin_rec_items),
            "active_financial_commitment_monthly_equiv_inr": fin_rec_monthly_equiv,
            "overdue_recurring_items": overdue_cons + overdue_fin,
            "income_meta": income_meta,
            "warnings": audit_warnings,
        },
    }


def simulate_daily_cashflow(
    cashflow_inputs: dict[str, Any],
    low_balance_buffer: float = DEFAULT_LOW_BALANCE_BUFFER_INR,
) -> dict[str, Any]:
    """Execute the deterministic day-by-day cash-flow simulation:
        B_d = B_{d-1} + I_d - E_d
    on standardized inputs returned by `build_cashflow_inputs(...)`.
    """
    if not np.isfinite(low_balance_buffer) or float(low_balance_buffer) < 0:
        raise ValueError("`low_balance_buffer` must be a non-negative finite number.")
    low_balance_buffer = round(float(low_balance_buffer), 2)

    as_of_date = str(cashflow_inputs["as_of_date"])
    start_date = str(cashflow_inputs["start_date"])
    end_date = str(cashflow_inputs["end_date"])
    horizon_days = int(cashflow_inputs["horizon_days"])
    starting_balance = round(float(cashflow_inputs["current_balance"]), 2)
    include_fin = bool(cashflow_inputs["include_financial_commitments"])

    income_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cons_bill_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fin_commit_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    user_bill_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for ev in cashflow_inputs.get("income_events", []):
        income_by_date[ev["date"]].append(ev)
    for ev in cashflow_inputs.get("recurring_household_bill_events", []):
        cons_bill_by_date[ev["date"]].append(ev)
    for ev in cashflow_inputs.get("recurring_financial_commitment_events", []):
        fin_commit_by_date[ev["date"]].append(ev)
    for ev in cashflow_inputs.get("user_confirmed_bill_events", []):
        user_bill_by_date[ev["date"]].append(ev)

    daily_trajectory: list[dict[str, Any]] = []
    running_balance = starting_balance

    already_in_deficit = starting_balance < -1e-9
    zero_balance_day: str | None = as_of_date if already_in_deficit else None
    days_until_zero: int | None = 0 if already_in_deficit else None
    triggering_day_record: dict[str, Any] | None = None

    min_balance = starting_balance
    min_balance_date = as_of_date
    first_low_buffer_date: str | None = (
        as_of_date if starting_balance < low_balance_buffer else None
    )
    days_below_zero = 0
    days_below_buffer = 0

    tot_income = 0.0
    tot_var_cons = 0.0
    tot_rec_cons = 0.0
    tot_user_bills = 0.0
    tot_fin_commits = 0.0

    cum_to_zero = {
        "income_inr": 0.0,
        "variable_consumption_inr": 0.0,
        "recurring_household_bills_inr": 0.0,
        "user_confirmed_bills_inr": 0.0,
        "financial_commitments_inr": 0.0,
    }

    for day_idx, var_entry in enumerate(cashflow_inputs["daily_variable_series"], start=1):
        d_str = str(var_entry["date"])
        opening_bal = round(running_balance, 2)

        incomes_today = income_by_date.get(d_str, [])
        cons_bills_today = cons_bill_by_date.get(d_str, [])
        fin_commits_today = fin_commit_by_date.get(d_str, [])
        user_bills_today = user_bill_by_date.get(d_str, [])

        inflow = round(sum(float(e["amount"]) for e in incomes_today), 2)
        var_spend = round(float(var_entry["amount"]), 2)
        rec_cons_spend = round(sum(float(e["amount"]) for e in cons_bills_today), 2)
        user_bill_spend = round(sum(float(e["amount"]) for e in user_bills_today), 2)
        fin_commit_spend = round(sum(float(e["amount"]) for e in fin_commits_today), 2)

        total_outflow = round(var_spend + rec_cons_spend + user_bill_spend + fin_commit_spend, 2)
        net_cf = round(inflow - total_outflow, 2)
        closing_bal = round(opening_bal + net_cf, 2)
        if abs(closing_bal) < 1e-9:
            closing_bal = 0.0

        day_events: list[dict[str, Any]] = []
        for e in incomes_today:
            day_events.append({
                "type": "income",
                "label": e["label"],
                "amount": float(e["amount"]),
                "source": e["source"],
            })
        for e in cons_bills_today:
            day_events.append({
                "type": "recurring_household_bill",
                "label": e["label"],
                "amount": float(e["amount"]),
                "source": e["source"],
            })
        for e in user_bills_today:
            day_events.append({
                "type": "user_confirmed_bill",
                "label": e["label"],
                "amount": float(e["amount"]),
                "source": e["source"],
            })
        for e in fin_commits_today:
            day_events.append({
                "type": "financial_commitment",
                "label": e["label"],
                "amount": float(e["amount"]),
                "source": e["source"],
            })

        day_record = {
            "day_index": day_idx,
            "date": d_str,
            "opening_balance_inr": opening_bal,
            "income_inflow_inr": inflow,
            "variable_consumption_inr": var_spend,
            "recurring_household_bills_inr": rec_cons_spend,
            "user_confirmed_bills_inr": user_bill_spend,
            "financial_commitments_inr": fin_commit_spend,
            "total_outflow_inr": total_outflow,
            "net_cashflow_inr": net_cf,
            "closing_balance_inr": closing_bal,
            "is_below_zero": bool(closing_bal < -1e-9),
            "is_below_buffer": bool(closing_bal < low_balance_buffer),
            "events": day_events,
        }
        daily_trajectory.append(day_record)

        tot_income += inflow
        tot_var_cons += var_spend
        tot_rec_cons += rec_cons_spend
        tot_user_bills += user_bill_spend
        tot_fin_commits += fin_commit_spend

        if zero_balance_day is None:
            cum_to_zero["income_inr"] += inflow
            cum_to_zero["variable_consumption_inr"] += var_spend
            cum_to_zero["recurring_household_bills_inr"] += rec_cons_spend
            cum_to_zero["user_confirmed_bills_inr"] += user_bill_spend
            cum_to_zero["financial_commitments_inr"] += fin_commit_spend

        if zero_balance_day is None and closing_bal < -1e-9:
            zero_balance_day = d_str
            days_until_zero = day_idx
            triggering_day_record = day_record

        if closing_bal < -1e-9:
            days_below_zero += 1
        if closing_bal < low_balance_buffer:
            days_below_buffer += 1
            if first_low_buffer_date is None:
                first_low_buffer_date = d_str

        if closing_bal < min_balance:
            min_balance = closing_bal
            min_balance_date = d_str

        running_balance = closing_bal

    ending_balance = round(running_balance, 2)
    total_outflow_horizon = round(tot_var_cons + tot_rec_cons + tot_user_bills + tot_fin_commits, 2)
    total_income_horizon = round(tot_income, 2)
    net_change_horizon = round(total_income_horizon - total_outflow_horizon, 2)
    excluded_fin_total = round(
        sum(float(e["amount"]) for e in cashflow_inputs.get("excluded_financial_commitment_events", [])), 2
    )

    if already_in_deficit:
        days_of_runway = 0
        runway_at_least_horizon = False
    elif days_until_zero is not None:
        days_of_runway = days_until_zero - 1
        runway_at_least_horizon = False
    else:
        days_of_runway = horizon_days
        runway_at_least_horizon = True

    if already_in_deficit:
        risk_level = "Critical"
        status_message = (
            f"Current balance (₹{starting_balance:,.2f}) is already below zero as of {as_of_date}."
        )
    elif zero_balance_day is not None and triggering_day_record is not None and days_until_zero is not None:
        risk_level = "Critical" if days_until_zero <= 7 else "High"
        status_message = (
            f"Projected balance falls below zero on {zero_balance_day} "
            f"(in {days_until_zero} day{'s' if days_until_zero != 1 else ''}; "
            f"projected end-of-day balance ₹{triggering_day_record['closing_balance_inr']:,.2f})."
        )
    elif min_balance < low_balance_buffer:
        risk_level = "Moderate"
        status_message = (
            f"{SAFE_HORIZON_MESSAGE} However, projected balance dips below the "
            f"₹{low_balance_buffer:,.2f} safety buffer on {first_low_buffer_date} "
            f"(minimum ₹{min_balance:,.2f} on {min_balance_date})."
        )
    else:
        risk_level = "Low"
        status_message = SAFE_HORIZON_MESSAGE

    outflow_denom = max(total_outflow_horizon, 1e-9)
    horizon_drivers = {
        "total_income_inr": total_income_horizon,
        "total_outflow_inr": total_outflow_horizon,
        "net_cashflow_inr": net_change_horizon,
        "outflow_breakdown_inr": {
            "variable_household_consumption": round(tot_var_cons, 2),
            "recurring_household_bills": round(tot_rec_cons, 2),
            "user_confirmed_bills": round(tot_user_bills, 2),
            "recurring_financial_commitments": round(tot_fin_commits, 2),
        },
        "outflow_share_pct": {
            "variable_household_consumption": round(tot_var_cons / outflow_denom * 100.0, 1) if total_outflow_horizon > 0 else 0.0,
            "recurring_household_bills": round(tot_rec_cons / outflow_denom * 100.0, 1) if total_outflow_horizon > 0 else 0.0,
            "user_confirmed_bills": round(tot_user_bills / outflow_denom * 100.0, 1) if total_outflow_horizon > 0 else 0.0,
            "recurring_financial_commitments": round(tot_fin_commits / outflow_denom * 100.0, 1) if total_outflow_horizon > 0 else 0.0,
        },
        "excluded_financial_commitments_inr": excluded_fin_total,
    }

    depletion_drivers: dict[str, Any] | None = None
    if already_in_deficit:
        depletion_drivers = {
            "cause": "starting_balance_negative",
            "starting_balance_inr": starting_balance,
        }
    elif triggering_day_record is not None:
        trigger_outflows = {
            "variable_household_consumption": triggering_day_record["variable_consumption_inr"],
            "recurring_household_bills": triggering_day_record["recurring_household_bills_inr"],
            "user_confirmed_bills": triggering_day_record["user_confirmed_bills_inr"],
            "recurring_financial_commitments": triggering_day_record["financial_commitments_inr"],
        }
        primary_trigger_component = max(trigger_outflows, key=lambda k: trigger_outflows[k])
        depletion_drivers = {
            "trigger_date": zero_balance_day,
            "trigger_day_opening_balance_inr": triggering_day_record["opening_balance_inr"],
            "trigger_day_outflow_inr": triggering_day_record["total_outflow_inr"],
            "trigger_day_closing_balance_inr": triggering_day_record["closing_balance_inr"],
            "primary_trigger_day_component": primary_trigger_component,
            "trigger_day_events": triggering_day_record["events"],
            "cumulative_to_zero_day_inr": {k: round(v, 2) for k, v in cum_to_zero.items()},
        }

    sim_warnings = list(cashflow_inputs.get("audit", {}).get("warnings", []))
    if not include_fin and excluded_fin_total > 0:
        sim_warnings.append(
            f"Financial commitments (₹{excluded_fin_total:,.2f} over {horizon_days} days) "
            "are excluded from cash debits (`include_financial_commitments=False`)."
        )
    if days_below_buffer > 0 and zero_balance_day is None:
        sim_warnings.append(
            f"Low-balance buffer alert: projected balance stays below ₹{low_balance_buffer:,.2f} "
            f"on {days_below_buffer} day(s) starting {first_low_buffer_date}."
        )
    if cashflow_inputs["audit"]["income_meta"].get("mode") == "historical_estimate":
        sim_warnings.append(
            "Income inflows are historical Salary estimates (not user-confirmed); confirm upcoming pay dates for higher accuracy."
        )

    confirmed_income_total = round(
        sum(float(e["amount"]) for e in cashflow_inputs.get("income_events", []) if not e.get("is_estimated", True)), 2
    )
    estimated_income_total = round(
        sum(float(e["amount"]) for e in cashflow_inputs.get("income_events", []) if e.get("is_estimated", True)), 2
    )

    return {
        "as_of_date": as_of_date,
        "forecast_start_date": start_date,
        "forecast_end_date": end_date,
        "horizon_days": horizon_days,
        "current_balance_inr": starting_balance,
        "zero_balance_day": zero_balance_day,
        "zero_balance_projected": bool(zero_balance_day is not None),
        "already_in_deficit": bool(already_in_deficit),
        "days_until_zero": days_until_zero,
        "days_of_runway": int(days_of_runway),
        "runway_at_least_horizon": bool(runway_at_least_horizon),
        "risk_level": risk_level,
        "status_message": status_message,
        "min_projected_balance_inr": round(float(min_balance), 2),
        "min_projected_balance_date": min_balance_date,
        "ending_balance_inr": ending_balance,
        "days_below_zero": int(days_below_zero),
        "low_balance_buffer_inr": low_balance_buffer,
        "first_low_buffer_date": first_low_buffer_date,
        "days_below_buffer": int(days_below_buffer),
        "include_financial_commitments": include_fin,
        "cashflow_drivers": horizon_drivers,
        "depletion_drivers": depletion_drivers,
        "provenance": {
            "confirmed_income_inr": confirmed_income_total,
            "estimated_income_inr": estimated_income_total,
            "confirmed_bills_inr": round(tot_user_bills, 2),
            "estimated_recurring_bills_inr": round(tot_rec_cons + tot_fin_commits, 2),
            "estimated_variable_consumption_inr": round(tot_var_cons, 2),
            "weekly_forecast": cashflow_inputs["weekly_forecast"],
            "daily_allocation": {
                "method": cashflow_inputs["daily_allocation"]["method"],
                "dow_weights": cashflow_inputs["daily_allocation"]["dow_weights"],
            },
            "income_mode": cashflow_inputs["audit"]["income_meta"].get("mode"),
        },
        "warnings": sim_warnings,
        "daily_trajectory": daily_trajectory,
    }


def predict_zero_balance_day(
    df_transactions: pd.DataFrame | None = None,
    current_balance: float = 0.0,
    as_of_date: str | pd.Timestamp | None = None,
    horizon_days: int = 30,
    allocation_method: str = DEFAULT_ALLOCATION_METHOD,
    include_financial_commitments: bool = True,
    use_historical_income_if_none: bool = True,
    use_detected_recurring_bills: bool = True,
    expected_income_schedule: list[dict[str, Any]] | None = None,
    upcoming_bills: list[dict[str, Any]] | None = None,
    weekly_spend_override: float | None = None,
    active_recurring_override: list[dict[str, Any]] | None = None,
    low_balance_buffer: float = DEFAULT_LOW_BALANCE_BUFFER_INR,
) -> dict[str, Any]:
    """Public ForeSight entry point for Zero-Balance Day Prediction.

    If `df_transactions` is None, loads the verified `dayfirst=True` ForeSight
    transaction ledger automatically via `src.nudge.load_verified_transactions()`.
    """
    if df_transactions is None:
        loaded = load_verified_transactions()
        df_transactions = loaded[0] if isinstance(loaded, tuple) else loaded

    cf_inputs = build_cashflow_inputs(
        df_transactions=df_transactions,
        current_balance=current_balance,
        as_of_date=as_of_date,
        horizon_days=horizon_days,
        allocation_method=allocation_method,
        include_financial_commitments=include_financial_commitments,
        use_historical_income_if_none=use_historical_income_if_none,
        use_detected_recurring_bills=use_detected_recurring_bills,
        expected_income_schedule=expected_income_schedule,
        upcoming_bills=upcoming_bills,
        weekly_spend_override=weekly_spend_override,
        active_recurring_override=active_recurring_override,
    )
    return simulate_daily_cashflow(cf_inputs, low_balance_buffer=low_balance_buffer)
