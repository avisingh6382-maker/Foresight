"""ForeSight — Smart Financial What-If Planner (Feature 10).

Deterministic scenario-comparison and goal-solving engine built directly on top
of ForeSight's validated `src.cashflow` daily simulation engine.

Design guarantees:
- Reuses `src.cashflow.build_cashflow_inputs` and `src.cashflow.simulate_daily_cashflow`
  without duplicating daily balance mechanics.
- Strictly causal `as_of_date` slicing across both category baselines (trailing 180-day
  ₹5,000-capped Household Consumption shares) and cash-flow inputs (zero future leakage).
- Zero double-counting between category cuts and overall weekly cuts (overall cuts
  apply strictly to untouched remaining categories, with explicit overlap audit).
- Strict scope separation between Household Consumption, recurring household bills,
  one-off shock bills, income adjustments, and Financial Commitments / Transfers.
- Built-in single-pass causal recurring caching inside `build_what_if_scenario_inputs`,
  `compare_what_if_scenarios`, and `solve_required_weekly_cut_to_avoid_zero` so multi-scenario
  dashboards and binary-search goal solvers run in seconds with bit-for-bit identical results.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

from src.cashflow import (
    DEFAULT_ALLOCATION_METHOD,
    DEFAULT_LOW_BALANCE_BUFFER_INR,
    SAFE_HORIZON_MESSAGE,
    build_cashflow_inputs,
    simulate_daily_cashflow,
)
from src.cashflow.zero_balance_predictor import _get_active_recurring_as_of
from src.nudge.nudge_generator import load_verified_transactions

P99_CAP_INR = 5000.0
DEFAULT_CATEGORY_WINDOW_DAYS = 180
MIN_WINDOW_TX_FOR_RECENT = 20
RISK_SEVERITY_ORDER = {"Low": 0, "Moderate": 1, "High": 2, "Critical": 3}


def _resolve_transactions(df_transactions: pd.DataFrame | None) -> pd.DataFrame:
    """Load verified ForeSight transactions when `df_transactions` is None."""
    if df_transactions is None:
        loaded = load_verified_transactions()
        df_tx = loaded[0] if isinstance(loaded, tuple) else loaded
        df_tx = df_tx.copy()
    else:
        df_tx = df_transactions.copy()

    if len(df_tx) > 0 and "Tx_Date" in df_tx.columns:
        df_tx["Tx_Date"] = pd.to_datetime(df_tx["Tx_Date"]).dt.normalize()
    return df_tx


def _resolve_as_of_timestamp(
    df_tx: pd.DataFrame,
    as_of_date: str | pd.Timestamp | None,
) -> pd.Timestamp:
    """Resolve and normalize `as_of_date` consistently with `src.cashflow`."""
    if as_of_date is None:
        if len(df_tx) == 0 or "Tx_Date" not in df_tx.columns or df_tx["Tx_Date"].dropna().empty:
            raise ValueError("`as_of_date` is required when `df_transactions` is empty.")
        return pd.Timestamp(df_tx["Tx_Date"].max()).normalize()
    return pd.Timestamp(as_of_date).normalize()


def _resolve_cached_recurring(
    df_tx: pd.DataFrame,
    as_of_ts: pd.Timestamp,
    use_detected_recurring_bills: bool,
    active_recurring_override: list[dict[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    """Precompute active recurring obligations strictly <= as_of_ts ONCE per call/batch."""
    if active_recurring_override is not None:
        return list(active_recurring_override)
    if not use_detected_recurring_bills:
        return None
    if len(df_tx) == 0:
        return []
    return _get_active_recurring_as_of(df_tx[df_tx["Tx_Date"] <= as_of_ts], as_of_ts)


def _match_merchant_key(merchant_name: str, query: str) -> bool:
    """Case-insensitive exact or substring match for recurring merchant levers."""
    m_low = str(merchant_name).strip().lower()
    q_low = str(query).strip().lower()
    return bool(q_low) and (m_low == q_low or q_low in m_low)


def compute_causal_category_baselines(
    df_transactions: pd.DataFrame,
    as_of_date: str | pd.Timestamp,
    variable_weekly_base_inr: float,
    window_days: int = DEFAULT_CATEGORY_WINDOW_DAYS,
    cap_inr: float = P99_CAP_INR,
    min_recent_tx: int = MIN_WINDOW_TX_FOR_RECENT,
) -> dict[str, Any]:
    """Estimate causal Household Consumption category shares strictly from `Tx_Date <= as_of_date`
    and map them onto `variable_weekly_base_inr` so category budgets sum exactly to the
    variable consumption base (zero overlap with scheduled recurring bills).
    """
    if not np.isfinite(variable_weekly_base_inr) or float(variable_weekly_base_inr) < 0:
        raise ValueError("`variable_weekly_base_inr` must be a non-negative finite number.")
    variable_weekly_base_inr = round(float(variable_weekly_base_inr), 2)

    as_of_ts = pd.Timestamp(as_of_date).normalize()
    df_tx = df_transactions.copy()
    if len(df_tx) > 0:
        df_tx["Tx_Date"] = pd.to_datetime(df_tx["Tx_Date"]).dt.normalize()
        cons_hist = df_tx[
            (df_tx["Tx_Date"] <= as_of_ts) & (df_tx["Payment_Scope"] == "Household Consumption")
        ].copy()
    else:
        cons_hist = df_tx

    if len(cons_hist) == 0 or variable_weekly_base_inr == 0.0:
        return {
            "as_of_date": as_of_ts.strftime("%Y-%m-%d"),
            "window_used": "empty_history" if len(cons_hist) == 0 else "zero_base",
            "tx_used": 0,
            "cap_inr": float(cap_inr),
            "variable_weekly_base_inr": variable_weekly_base_inr,
            "category_shares": {},
            "category_weekly_inr": {},
            "canonical_lookup": {},
            "history_max_tx_date_used": None,
        }

    cons_hist["Amount_Capped"] = cons_hist["Amount"].clip(upper=float(cap_inr))
    recent_slice = cons_hist[
        cons_hist["Tx_Date"] > as_of_ts - pd.Timedelta(days=int(window_days))
    ].copy()

    if len(recent_slice) >= int(min_recent_tx):
        active_slice = recent_slice
        window_label = f"trailing_{int(window_days)}d_capped"
    else:
        active_slice = cons_hist
        window_label = "all_time_capped_fallback"

    cat_sums = (
        active_slice.groupby("Category_Clean")["Amount_Capped"].sum().sort_values(ascending=False)
    )
    tot_capped = float(cat_sums.sum())
    if tot_capped <= 0:
        return {
            "as_of_date": as_of_ts.strftime("%Y-%m-%d"),
            "window_used": "zero_spend",
            "tx_used": int(len(active_slice)),
            "cap_inr": float(cap_inr),
            "variable_weekly_base_inr": variable_weekly_base_inr,
            "category_shares": {},
            "category_weekly_inr": {},
            "canonical_lookup": {},
            "history_max_tx_date_used": str(active_slice["Tx_Date"].max().date()),
        }

    shares = {str(cat): float(val / tot_capped) for cat, val in cat_sums.items()}

    raw_weekly = {cat: variable_weekly_base_inr * sh for cat, sh in shares.items()}
    rounded_weekly = {cat: round(v, 2) for cat, v in raw_weekly.items()}
    penny_diff = round(variable_weekly_base_inr - sum(rounded_weekly.values()), 2)
    if abs(penny_diff) >= 0.01 and len(rounded_weekly) > 0:
        top_cat = next(iter(rounded_weekly.keys()))
        rounded_weekly[top_cat] = round(rounded_weekly[top_cat] + penny_diff, 2)

    all_known_cats = sorted(cons_hist["Category_Clean"].astype(str).unique())
    canonical_lookup = {c.strip().lower(): c for c in all_known_cats}
    for c in all_known_cats:
        if c not in shares:
            shares[c] = 0.0
            rounded_weekly[c] = 0.0

    return {
        "as_of_date": as_of_ts.strftime("%Y-%m-%d"),
        "window_used": window_label,
        "tx_used": int(len(active_slice)),
        "cap_inr": float(cap_inr),
        "variable_weekly_base_inr": variable_weekly_base_inr,
        "category_shares": {k: round(v, 6) for k, v in shares.items()},
        "category_weekly_inr": rounded_weekly,
        "canonical_lookup": canonical_lookup,
        "history_max_tx_date_used": str(active_slice["Tx_Date"].max().date()),
    }


def resolve_modified_weekly_budget(
    category_baselines: dict[str, Any],
    category_pct_adjustments: dict[str, float] | None = None,
    category_weekly_amount_adjustments: dict[str, float] | None = None,
    overall_weekly_pct_adjustment: float | None = None,
    overall_weekly_amount_adjustment: float | None = None,
    target_weekly_spend_inr: float | None = None,
) -> dict[str, Any]:
    """Compute the modified weekly variable Household Consumption budget while strictly
    preventing double-counting between category cuts and overall weekly cuts.
    """
    base_weekly = round(float(category_baselines["variable_weekly_base_inr"]), 2)
    cat_weekly_base: dict[str, float] = dict(category_baselines["category_weekly_inr"])
    canon_lookup: dict[str, str] = dict(category_baselines["canonical_lookup"])
    warnings_out: list[str] = []

    rel_weekly_count = sum(
        x is not None
        for x in [
            overall_weekly_pct_adjustment,
            overall_weekly_amount_adjustment,
            target_weekly_spend_inr,
        ]
    )
    if rel_weekly_count > 1:
        raise ValueError(
            "Specify at most one of `overall_weekly_pct_adjustment`, "
            "`overall_weekly_amount_adjustment`, or `target_weekly_spend_inr`."
        )

    if overall_weekly_pct_adjustment is not None:
        if (
            not np.isfinite(overall_weekly_pct_adjustment)
            or float(overall_weekly_pct_adjustment) < -100.0
            or float(overall_weekly_pct_adjustment) > 500.0
        ):
            raise ValueError("`overall_weekly_pct_adjustment` must be between -100.0 and +500.0 (%).")
    if overall_weekly_amount_adjustment is not None:
        if not np.isfinite(overall_weekly_amount_adjustment):
            raise ValueError("`overall_weekly_amount_adjustment` must be a finite numeric value.")
    if target_weekly_spend_inr is not None:
        if not np.isfinite(target_weekly_spend_inr) or float(target_weekly_spend_inr) < 0.0:
            raise ValueError("`target_weekly_spend_inr` must be a non-negative finite number.")

    cat_pct = category_pct_adjustments or {}
    cat_amt = category_weekly_amount_adjustments or {}

    resolved_pct: dict[str, float] = {}
    for raw_k, pct in cat_pct.items():
        if not np.isfinite(pct) or float(pct) < -100.0 or float(pct) > 500.0:
            raise ValueError(
                f"Invalid percentage adjustment for '{raw_k}': {pct} (must be in [-100, +500])."
            )
        norm_k = str(raw_k).strip().lower()
        canon_k = canon_lookup.get(norm_k)
        if canon_k is None:
            warnings_out.append(
                f"Category '{raw_k}' not found in historical consumption; adjustment skipped."
            )
            continue
        if canon_k in resolved_pct:
            raise ValueError(f"Duplicate percentage adjustment provided for category '{canon_k}'.")
        resolved_pct[canon_k] = float(pct)

    resolved_amt: dict[str, float] = {}
    for raw_k, delta_inr in cat_amt.items():
        if not np.isfinite(delta_inr):
            raise ValueError(f"Invalid weekly rupee adjustment for '{raw_k}': {delta_inr}.")
        norm_k = str(raw_k).strip().lower()
        canon_k = canon_lookup.get(norm_k)
        if canon_k is None:
            warnings_out.append(
                f"Category '{raw_k}' not found in historical consumption; adjustment skipped."
            )
            continue
        if canon_k in resolved_pct or canon_k in resolved_amt:
            raise ValueError(
                f"Category '{canon_k}' cannot receive both percentage and rupee adjustments simultaneously."
            )
        resolved_amt[canon_k] = float(delta_inr)

    targeted_cats = set(resolved_pct.keys()) | set(resolved_amt.keys())
    has_any_modification = bool(targeted_cats) or (rel_weekly_count > 0)

    if not has_any_modification:
        return {
            "was_modified": False,
            "baseline_weekly_inr": base_weekly,
            "modified_weekly_inr": base_weekly,
            "net_weekly_delta_inr": 0.0,
            "net_weekly_delta_pct": 0.0,
            "targeted_categories_baseline_inr": 0.0,
            "remaining_categories_baseline_inr": base_weekly,
            "category_delta_weekly_inr": 0.0,
            "remainder_delta_weekly_inr": 0.0,
            "double_counting_prevented_weekly_inr": 0.0,
            "overlap_policy": "non_overlapping_remainder",
            "category_breakdown": [],
            "warnings": warnings_out,
        }

    cat_breakdown = []
    targeted_base_total = 0.0
    targeted_new_total = 0.0

    for cat in sorted(targeted_cats):
        b_val = round(float(cat_weekly_base.get(cat, 0.0)), 2)
        targeted_base_total += b_val
        if cat in resolved_pct:
            pct = resolved_pct[cat]
            raw_delta = b_val * (pct / 100.0)
            new_val = max(0.0, round(b_val + raw_delta, 2))
            mode = f"{pct:+.1f}%"
        else:
            delta_req = resolved_amt[cat]
            new_val = max(0.0, round(b_val + delta_req, 2))
            if b_val + delta_req < -1e-9:
                warnings_out.append(
                    f"Cut of ₹{abs(delta_req):,.2f}/wk on '{cat}' exceeded its ₹{b_val:,.2f}/wk baseline; clamped to ₹0.00."
                )
            mode = f"₹{delta_req:+,.2f}/wk"

        actual_delta = round(new_val - b_val, 2)
        targeted_new_total += new_val
        cat_breakdown.append({
            "category": cat,
            "adjustment_spec": mode,
            "baseline_weekly_inr": b_val,
            "modified_weekly_inr": new_val,
            "weekly_delta_inr": actual_delta,
        })

    targeted_base_total = round(targeted_base_total, 2)
    targeted_new_total = round(targeted_new_total, 2)
    category_delta_total = round(targeted_new_total - targeted_base_total, 2)

    remaining_base_total = round(max(0.0, base_weekly - targeted_base_total), 2)
    remaining_new_total = remaining_base_total
    double_counting_prevented = 0.0

    if overall_weekly_pct_adjustment is not None:
        pct_w = float(overall_weekly_pct_adjustment)
        remaining_new_total = max(0.0, round(remaining_base_total * (1.0 + pct_w / 100.0), 2))
        if targeted_base_total > 0 and pct_w != 0.0:
            double_counting_prevented = round(abs(targeted_base_total * (pct_w / 100.0)), 2)
            warnings_out.append(
                f"Anti-double-counting applied: overall {pct_w:+.1f}% weekly adjustment was applied "
                f"strictly to the ₹{remaining_base_total:,.2f}/wk untouched remainder (avoiding "
                f"₹{double_counting_prevented:,.2f}/wk overlap on adjusted categories)."
            )
    elif overall_weekly_amount_adjustment is not None:
        amt_w = float(overall_weekly_amount_adjustment)
        remaining_new_total = max(0.0, round(remaining_base_total + amt_w, 2))
        if remaining_base_total + amt_w < -1e-9:
            clamped_overlap = round(abs(remaining_base_total + amt_w), 2)
            double_counting_prevented = clamped_overlap
            warnings_out.append(
                f"Overall weekly cut (₹{abs(amt_w):,.2f}/wk) exceeded untouched remainder "
                f"(₹{remaining_base_total:,.2f}/wk); remainder clamped to ₹0.00 so adjusted categories "
                f"were not double-cut (prevented ₹{clamped_overlap:,.2f}/wk overlap)."
            )
    elif target_weekly_spend_inr is not None:
        target_w = round(float(target_weekly_spend_inr), 2)
        post_cat_total = round(targeted_new_total + remaining_base_total, 2)
        residual_needed = round(target_w - post_cat_total, 2)
        if targeted_base_total > 0 and category_delta_total != 0.0:
            double_counting_prevented = round(abs(category_delta_total), 2)
        if remaining_base_total + residual_needed < -1e-9:
            remaining_new_total = 0.0
            scale_ratio = target_w / max(targeted_new_total, 1e-9) if targeted_new_total > 0 else 0.0
            targeted_new_total = target_w
            warnings_out.append(
                f"Target weekly spend (₹{target_w:,.2f}/wk) is below the post-adjustment targeted "
                f"categories alone; untouched remainder set to ₹0.00 and targeted categories scaled "
                f"proportionally ({scale_ratio:.2f}x) to meet exact target."
            )
        else:
            remaining_new_total = round(remaining_base_total + residual_needed, 2)

    modified_weekly = round(max(0.0, targeted_new_total + remaining_new_total), 2)
    remainder_delta_total = round(remaining_new_total - remaining_base_total, 2)
    net_delta = round(modified_weekly - base_weekly, 2)
    net_delta_pct = round((net_delta / base_weekly) * 100.0, 2) if base_weekly > 0 else 0.0

    return {
        "was_modified": True,
        "baseline_weekly_inr": base_weekly,
        "modified_weekly_inr": modified_weekly,
        "net_weekly_delta_inr": net_delta,
        "net_weekly_delta_pct": net_delta_pct,
        "targeted_categories_baseline_inr": targeted_base_total,
        "remaining_categories_baseline_inr": remaining_base_total,
        "category_delta_weekly_inr": category_delta_total,
        "remainder_delta_weekly_inr": remainder_delta_total,
        "double_counting_prevented_weekly_inr": double_counting_prevented,
        "overlap_policy": "non_overlapping_remainder",
        "category_breakdown": cat_breakdown,
        "warnings": warnings_out,
    }


def build_what_if_scenario_inputs(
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
    # --- What-If Modification Levers ---
    balance_delta_inr: float = 0.0,
    category_pct_adjustments: dict[str, float] | None = None,
    category_weekly_amount_adjustments: dict[str, float] | None = None,
    overall_weekly_pct_adjustment: float | None = None,
    overall_weekly_amount_adjustment: float | None = None,
    target_weekly_spend_inr: float | None = None,
    modified_include_financial_commitments: bool | None = None,
    paused_recurring_merchants: list[str] | None = None,
    recurring_amount_overrides: dict[str, float] | None = None,
    income_pct_adjustment: float | None = None,
    income_amount_adjustment: float | None = None,
    extra_income_events: list[dict[str, Any]] | None = None,
    extra_bill_events: list[dict[str, Any]] | None = None,
    category_window_days: int = DEFAULT_CATEGORY_WINDOW_DAYS,
) -> dict[str, Any]:
    """Build paired, strictly leak-free `(baseline_inputs, modified_inputs)` dicts
    ready for `src.cashflow.simulate_daily_cashflow(...)`.
    """
    if not np.isfinite(balance_delta_inr):
        raise ValueError("`balance_delta_inr` must be a finite numeric value.")
    if income_pct_adjustment is not None and income_amount_adjustment is not None:
        raise ValueError("Specify at most one of `income_pct_adjustment` or `income_amount_adjustment`.")
    if income_pct_adjustment is not None:
        if (
            not np.isfinite(income_pct_adjustment)
            or float(income_pct_adjustment) < -100.0
            or float(income_pct_adjustment) > 500.0
        ):
            raise ValueError("`income_pct_adjustment` must be between -100.0 and +500.0 (%).")
    if income_amount_adjustment is not None and not np.isfinite(income_amount_adjustment):
        raise ValueError("`income_amount_adjustment` must be a finite numeric value.")

    df_tx = _resolve_transactions(df_transactions)
    as_of_ts = _resolve_as_of_timestamp(df_tx, as_of_date)

    # Single-pass causal recurring resolution (reused for Baseline & Modified)
    cached_recurring = _resolve_cached_recurring(
        df_tx=df_tx,
        as_of_ts=as_of_ts,
        use_detected_recurring_bills=use_detected_recurring_bills,
        active_recurring_override=active_recurring_override,
    )

    # 1. Baseline Cash-Flow Inputs via validated `src.cashflow`
    baseline_inputs = build_cashflow_inputs(
        df_transactions=df_tx,
        current_balance=current_balance,
        as_of_date=as_of_ts,
        horizon_days=horizon_days,
        allocation_method=allocation_method,
        include_financial_commitments=include_financial_commitments,
        use_historical_income_if_none=use_historical_income_if_none,
        use_detected_recurring_bills=use_detected_recurring_bills,
        expected_income_schedule=expected_income_schedule,
        upcoming_bills=upcoming_bills,
        weekly_spend_override=weekly_spend_override,
        active_recurring_override=cached_recurring,
    )

    as_of_str = baseline_inputs["as_of_date"]
    base_var_weekly = float(baseline_inputs["weekly_forecast"]["variable_weekly_consumption_base_inr"])
    planner_warnings: list[str] = []

    # 2. Causal Category Baseline & Anti-Double-Counting Weekly Budget Resolution
    category_baselines = compute_causal_category_baselines(
        df_transactions=df_tx,
        as_of_date=as_of_ts,
        variable_weekly_base_inr=base_var_weekly,
        window_days=category_window_days,
    )
    budget_resolution = resolve_modified_weekly_budget(
        category_baselines=category_baselines,
        category_pct_adjustments=category_pct_adjustments,
        category_weekly_amount_adjustments=category_weekly_amount_adjustments,
        overall_weekly_pct_adjustment=overall_weekly_pct_adjustment,
        overall_weekly_amount_adjustment=overall_weekly_amount_adjustment,
        target_weekly_spend_inr=target_weekly_spend_inr,
    )
    planner_warnings.extend(budget_resolution["warnings"])

    # 3. Scoped Recurring Schedule Modifications (Pause / Override Amounts)
    mod_include_fin = (
        include_financial_commitments
        if modified_include_financial_commitments is None
        else bool(modified_include_financial_commitments)
    )
    paused_queries = [str(q).strip() for q in (paused_recurring_merchants or []) if str(q).strip()]
    override_map = recurring_amount_overrides or {}
    for k, v in override_map.items():
        if not np.isfinite(v) or float(v) < 0:
            raise ValueError(f"Recurring override for '{k}' must be a non-negative finite number.")

    recurring_modified = bool(paused_queries) or bool(override_map)
    recurring_mod_log: list[dict[str, Any]] = []
    mod_active_recurring_arg = cached_recurring

    if recurring_modified:
        base_rec_items = copy.deepcopy(list(cached_recurring)) if cached_recurring is not None else []
        matched_pause_queries = set()
        matched_override_keys = set()
        new_rec_items = []

        for item in base_rec_items:
            m_name = str(item.get("Merchant_Name", ""))
            scope = str(item.get("Payment_Scope", "Household Consumption"))
            orig_amt = round(float(item.get("Expected_Next_Amount", 0.0)), 2)

            p_hit = next((q for q in paused_queries if _match_merchant_key(m_name, q)), None)
            if p_hit is not None:
                matched_pause_queries.add(p_hit)
                recurring_mod_log.append({
                    "merchant_name": m_name,
                    "payment_scope": scope,
                    "action": "paused",
                    "original_amount_inr": orig_amt,
                    "modified_amount_inr": 0.0,
                })
                continue

            o_hit = next((k for k in override_map.keys() if _match_merchant_key(m_name, k)), None)
            if o_hit is not None:
                matched_override_keys.add(o_hit)
                new_amt = round(float(override_map[o_hit]), 2)
                updated_item = copy.deepcopy(item)
                if new_amt == 0.0:
                    recurring_mod_log.append({
                        "merchant_name": m_name,
                        "payment_scope": scope,
                        "action": "overridden_to_zero",
                        "original_amount_inr": orig_amt,
                        "modified_amount_inr": 0.0,
                    })
                    continue
                ratio = new_amt / max(orig_amt, 1e-9) if orig_amt > 0 else 1.0
                updated_item["Expected_Next_Amount"] = new_amt
                if "Monthly_Equivalent_INR" in updated_item:
                    updated_item["Monthly_Equivalent_INR"] = round(
                        float(updated_item["Monthly_Equivalent_INR"]) * ratio, 2
                    )
                new_rec_items.append(updated_item)
                recurring_mod_log.append({
                    "merchant_name": m_name,
                    "payment_scope": scope,
                    "action": "amount_overridden",
                    "original_amount_inr": orig_amt,
                    "modified_amount_inr": new_amt,
                })
            else:
                new_rec_items.append(item)

        for q in paused_queries:
            if q not in matched_pause_queries:
                planner_warnings.append(
                    f"Paused merchant filter '{q}' did not match any active recurring item."
                )
        for k in override_map.keys():
            if k not in matched_override_keys:
                planner_warnings.append(
                    f"Recurring amount override '{k}' did not match any active recurring item."
                )

        mod_active_recurring_arg = new_rec_items

    # 4. Income Schedule Modifications
    income_modified = (
        (income_pct_adjustment is not None)
        or (income_amount_adjustment is not None)
        or bool(extra_income_events)
    )
    mod_income_arg = expected_income_schedule
    if income_modified:
        base_inc_events = copy.deepcopy(baseline_inputs["income_events"])
        adjusted_inc_events = []
        for ev in base_inc_events:
            amt = float(ev["amount"])
            if income_pct_adjustment is not None:
                new_amt = max(0.0, round(amt * (1.0 + float(income_pct_adjustment) / 100.0), 2))
            elif income_amount_adjustment is not None:
                new_amt = max(0.0, round(amt + float(income_amount_adjustment), 2))
            else:
                new_amt = amt
            if new_amt > 0:
                adjusted_inc_events.append({
                    "date": ev["date"],
                    "amount": new_amt,
                    "label": ev["label"],
                    "payment_scope": "Income",
                })
        for ev in (extra_income_events or []):
            adjusted_inc_events.append(dict(ev))
        mod_income_arg = adjusted_inc_events

    # 5. Upcoming Bills Modifications
    mod_bills_arg = upcoming_bills
    if extra_bill_events:
        mod_bills_arg = list(upcoming_bills or []) + [dict(ev) for ev in extra_bill_events]

    # 6. Variable Weekly Spend Override (prevents paused recurring Household bills from leaking back)
    if budget_resolution["was_modified"]:
        mod_weekly_override = budget_resolution["modified_weekly_inr"]
    elif recurring_modified:
        mod_weekly_override = base_var_weekly
    else:
        mod_weekly_override = weekly_spend_override

    mod_balance = round(float(current_balance) + float(balance_delta_inr), 2)

    modified_inputs = build_cashflow_inputs(
        df_transactions=df_tx,
        current_balance=mod_balance,
        as_of_date=as_of_ts,
        horizon_days=horizon_days,
        allocation_method=allocation_method,
        include_financial_commitments=mod_include_fin,
        use_historical_income_if_none=use_historical_income_if_none,
        use_detected_recurring_bills=use_detected_recurring_bills,
        expected_income_schedule=mod_income_arg,
        upcoming_bills=mod_bills_arg,
        weekly_spend_override=mod_weekly_override,
        active_recurring_override=mod_active_recurring_arg,
    )

    return {
        "as_of_date": as_of_str,
        "horizon_days": int(horizon_days),
        "baseline_inputs": baseline_inputs,
        "modified_inputs": modified_inputs,
        "category_baselines": category_baselines,
        "budget_resolution": budget_resolution,
        "recurring_modifications": recurring_mod_log,
        "modification_flags": {
            "balance_modified": abs(float(balance_delta_inr)) > 1e-9,
            "variable_budget_modified": bool(budget_resolution["was_modified"]),
            "commitments_toggled": bool(mod_include_fin != include_financial_commitments),
            "recurring_items_modified": bool(recurring_mod_log),
            "income_modified": bool(income_modified),
            "extra_bills_added": bool(extra_bill_events),
        },
        "planner_warnings": planner_warnings,
    }


def _classify_zbd_outcome(base_sim: dict[str, Any], mod_sim: dict[str, Any]) -> str:
    """Categorize how the What-If modification changed Zero-Balance Day status."""
    b_proj = bool(base_sim["zero_balance_projected"])
    m_proj = bool(mod_sim["zero_balance_projected"])

    if not b_proj and not m_proj:
        return "remained_safe"
    if b_proj and not m_proj:
        return "eliminated_deficit"
    if not b_proj and m_proj:
        return "new_deficit_introduced"

    b_days = int(base_sim["days_until_zero"])
    m_days = int(mod_sim["days_until_zero"])
    if m_days > b_days:
        return "delayed_deficit"
    if m_days < b_days:
        return "accelerated_deficit"
    return "unchanged_deficit"


def _build_impact_summary(
    scenario_name: str,
    base_sim: dict[str, Any],
    mod_sim: dict[str, Any],
    outcome: str,
    runway_delta: int,
    ending_delta: float,
    min_bal_delta: float,
) -> str:
    """Generate a clear, horizon-honest plain-English comparison summary."""
    horizon = int(base_sim["horizon_days"])
    b_zbd = base_sim["zero_balance_day"]
    m_zbd = mod_sim["zero_balance_day"]

    if outcome == "eliminated_deficit":
        lead = (
            f"Eliminates the projected {b_zbd} Zero-Balance Day — {SAFE_HORIZON_MESSAGE} "
            f"(+{runway_delta} day(s) of runway within the {horizon}-day window)."
        )
    elif outcome == "delayed_deficit":
        lead = (
            f"Delays Zero-Balance Day by {runway_delta} day(s) ({b_zbd} -> {m_zbd}), "
            f"though a deficit is still projected within the {horizon}-day window."
        )
    elif outcome == "accelerated_deficit":
        lead = (
            f"Accelerates Zero-Balance Day by {abs(runway_delta)} day(s) ({b_zbd} -> {m_zbd})."
        )
    elif outcome == "new_deficit_introduced":
        lead = (
            f"Introduces a new Zero-Balance Day on {m_zbd} (day {mod_sim['days_until_zero']}) "
            f"where Baseline stayed non-negative across the {horizon}-day window."
        )
    elif outcome == "unchanged_deficit":
        lead = (
            f"Zero-Balance Day remains on {m_zbd} (0 runway days changed within the {horizon}-day window)."
        )
    else:
        lead = (
            f"Both Baseline and '{scenario_name}' stay non-negative across the {horizon}-day forecast period."
        )

    tail = (
        f" Ending balance changes by ₹{ending_delta:+,.2f} "
        f"(minimum balance ₹{min_bal_delta:+,.2f}); "
        f"risk {base_sim['risk_level']} -> {mod_sim['risk_level']}."
    )
    return lead + tail


def run_what_if_scenario(
    df_transactions: pd.DataFrame | None = None,
    current_balance: float = 0.0,
    scenario_name: str = "Custom What-If Scenario",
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
    # --- What-If Levers ---
    balance_delta_inr: float = 0.0,
    category_pct_adjustments: dict[str, float] | None = None,
    category_weekly_amount_adjustments: dict[str, float] | None = None,
    overall_weekly_pct_adjustment: float | None = None,
    overall_weekly_amount_adjustment: float | None = None,
    target_weekly_spend_inr: float | None = None,
    modified_include_financial_commitments: bool | None = None,
    paused_recurring_merchants: list[str] | None = None,
    recurring_amount_overrides: dict[str, float] | None = None,
    income_pct_adjustment: float | None = None,
    income_amount_adjustment: float | None = None,
    extra_income_events: list[dict[str, Any]] | None = None,
    extra_bill_events: list[dict[str, Any]] | None = None,
    category_window_days: int = DEFAULT_CATEGORY_WINDOW_DAYS,
    include_full_trajectories: bool = True,
) -> dict[str, Any]:
    """Public ForeSight entry point for Feature 10 — Smart Financial What-If Planner."""
    paired = build_what_if_scenario_inputs(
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
        balance_delta_inr=balance_delta_inr,
        category_pct_adjustments=category_pct_adjustments,
        category_weekly_amount_adjustments=category_weekly_amount_adjustments,
        overall_weekly_pct_adjustment=overall_weekly_pct_adjustment,
        overall_weekly_amount_adjustment=overall_weekly_amount_adjustment,
        target_weekly_spend_inr=target_weekly_spend_inr,
        modified_include_financial_commitments=modified_include_financial_commitments,
        paused_recurring_merchants=paused_recurring_merchants,
        recurring_amount_overrides=recurring_amount_overrides,
        income_pct_adjustment=income_pct_adjustment,
        income_amount_adjustment=income_amount_adjustment,
        extra_income_events=extra_income_events,
        extra_bill_events=extra_bill_events,
        category_window_days=category_window_days,
    )

    base_sim = simulate_daily_cashflow(paired["baseline_inputs"], low_balance_buffer=low_balance_buffer)
    mod_sim = simulate_daily_cashflow(paired["modified_inputs"], low_balance_buffer=low_balance_buffer)

    outcome = _classify_zbd_outcome(base_sim, mod_sim)
    runway_delta = int(mod_sim["days_of_runway"]) - int(base_sim["days_of_runway"])
    ending_delta = round(float(mod_sim["ending_balance_inr"]) - float(base_sim["ending_balance_inr"]), 2)
    min_bal_delta = round(
        float(mod_sim["min_projected_balance_inr"]) - float(base_sim["min_projected_balance_inr"]), 2
    )
    outflow_delta = round(
        float(mod_sim["cashflow_drivers"]["total_outflow_inr"])
        - float(base_sim["cashflow_drivers"]["total_outflow_inr"]),
        2,
    )
    income_delta = round(
        float(mod_sim["cashflow_drivers"]["total_income_inr"])
        - float(base_sim["cashflow_drivers"]["total_income_inr"]),
        2,
    )
    net_savings_impact = round(income_delta - outflow_delta, 2)

    base_risk = str(base_sim["risk_level"])
    mod_risk = str(mod_sim["risk_level"])
    risk_improved = RISK_SEVERITY_ORDER[mod_risk] < RISK_SEVERITY_ORDER[base_risk]
    risk_worsened = RISK_SEVERITY_ORDER[mod_risk] > RISK_SEVERITY_ORDER[base_risk]

    daily_comp = []
    for b_day, m_day in zip(base_sim["daily_trajectory"], mod_sim["daily_trajectory"]):
        bal_diff = round(float(m_day["closing_balance_inr"]) - float(b_day["closing_balance_inr"]), 2)
        cum_cf_saving = round(bal_diff - float(balance_delta_inr), 2)
        daily_comp.append({
            "day_index": int(b_day["day_index"]),
            "date": str(b_day["date"]),
            "baseline_closing_balance_inr": float(b_day["closing_balance_inr"]),
            "modified_closing_balance_inr": float(m_day["closing_balance_inr"]),
            "balance_delta_inr": bal_diff,
            "cumulative_cashflow_improvement_inr": cum_cf_saving,
        })

    impact_summary = _build_impact_summary(
        scenario_name=scenario_name,
        base_sim=base_sim,
        mod_sim=mod_sim,
        outcome=outcome,
        runway_delta=runway_delta,
        ending_delta=ending_delta,
        min_bal_delta=min_bal_delta,
    )

    def _compact_summary(sim: dict[str, Any]) -> dict[str, Any]:
        return {
            "current_balance_inr": sim["current_balance_inr"],
            "zero_balance_day": sim["zero_balance_day"],
            "zero_balance_projected": sim["zero_balance_projected"],
            "days_until_zero": sim["days_until_zero"],
            "days_of_runway": sim["days_of_runway"],
            "runway_at_least_horizon": sim["runway_at_least_horizon"],
            "min_projected_balance_inr": sim["min_projected_balance_inr"],
            "min_projected_balance_date": sim["min_projected_balance_date"],
            "ending_balance_inr": sim["ending_balance_inr"],
            "days_below_zero": sim["days_below_zero"],
            "days_below_buffer": sim["days_below_buffer"],
            "risk_level": sim["risk_level"],
            "status_message": sim["status_message"],
            "include_financial_commitments": sim["include_financial_commitments"],
            "total_income_inr": sim["cashflow_drivers"]["total_income_inr"],
            "total_outflow_inr": sim["cashflow_drivers"]["total_outflow_inr"],
            "outflow_breakdown_inr": sim["cashflow_drivers"]["outflow_breakdown_inr"],
        }

    all_warnings = list(paired["planner_warnings"])
    for w in mod_sim.get("warnings", []):
        if w not in all_warnings:
            all_warnings.append(w)

    result: dict[str, Any] = {
        "scenario_name": str(scenario_name),
        "as_of_date": paired["as_of_date"],
        "forecast_start_date": base_sim["forecast_start_date"],
        "forecast_end_date": base_sim["forecast_end_date"],
        "horizon_days": paired["horizon_days"],
        "allocation_method": base_sim["provenance"]["daily_allocation"]["method"],
        "low_balance_buffer_inr": base_sim["low_balance_buffer_inr"],
        "baseline_summary": _compact_summary(base_sim),
        "modified_summary": _compact_summary(mod_sim),
        "comparison": {
            "zero_balance_outcome": outcome,
            "original_zero_balance_day": base_sim["zero_balance_day"],
            "modified_zero_balance_day": mod_sim["zero_balance_day"],
            "days_of_runway_delta": runway_delta,
            "runway_delta_is_lower_bound": bool(
                mod_sim["runway_at_least_horizon"] and not base_sim["runway_at_least_horizon"]
            ),
            "ending_balance_delta_inr": ending_delta,
            "min_projected_balance_delta_inr": min_bal_delta,
            "total_outflow_delta_inr": outflow_delta,
            "total_income_delta_inr": income_delta,
            "net_savings_impact_inr": net_savings_impact,
            "starting_balance_delta_inr": round(float(balance_delta_inr), 2),
            "days_below_zero_delta": int(mod_sim["days_below_zero"]) - int(base_sim["days_below_zero"]),
            "days_below_buffer_delta": int(mod_sim["days_below_buffer"]) - int(base_sim["days_below_buffer"]),
            "risk_level_original": base_risk,
            "risk_level_modified": mod_risk,
            "risk_transition": f"{base_risk} -> {mod_risk}",
            "risk_improved": risk_improved,
            "risk_worsened": risk_worsened,
            "impact_summary": impact_summary,
        },
        "modifications_applied": {
            "flags": paired["modification_flags"],
            "weekly_budget_resolution": paired["budget_resolution"],
            "recurring_modifications": paired["recurring_modifications"],
            "category_baseline_meta": {
                "window_used": paired["category_baselines"]["window_used"],
                "tx_used": paired["category_baselines"]["tx_used"],
                "cap_inr": paired["category_baselines"]["cap_inr"],
                "history_max_tx_date_used": paired["category_baselines"]["history_max_tx_date_used"],
            },
        },
        "warnings": all_warnings,
        "daily_comparison_trajectory": daily_comp,
    }

    if include_full_trajectories:
        result["baseline_full_simulation"] = base_sim
        result["modified_full_simulation"] = mod_sim

    return result


def compare_what_if_scenarios(
    df_transactions: pd.DataFrame | None = None,
    current_balance: float = 0.0,
    scenario_specs: list[dict[str, Any]] | None = None,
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
    include_full_trajectories: bool = False,
) -> dict[str, Any]:
    """Evaluate and deterministically rank multiple named What-If scenarios against a
    shared Baseline using single-pass recurring caching for fast batch execution.
    """
    if not scenario_specs:
        raise ValueError("`scenario_specs` must contain at least one scenario specification dict.")

    df_tx = _resolve_transactions(df_transactions)
    as_of_ts = _resolve_as_of_timestamp(df_tx, as_of_date)
    cached_recurring = _resolve_cached_recurring(
        df_tx=df_tx,
        as_of_ts=as_of_ts,
        use_detected_recurring_bills=use_detected_recurring_bills,
        active_recurring_override=active_recurring_override,
    )

    results = []
    for idx, spec in enumerate(scenario_specs, start=1):
        spec_copy = dict(spec)
        s_name = str(spec_copy.pop("scenario_name", f"Scenario_{idx}"))
        res = run_what_if_scenario(
            df_transactions=df_tx,
            current_balance=current_balance,
            scenario_name=s_name,
            as_of_date=as_of_ts,
            horizon_days=horizon_days,
            allocation_method=allocation_method,
            include_financial_commitments=include_financial_commitments,
            use_historical_income_if_none=use_historical_income_if_none,
            use_detected_recurring_bills=use_detected_recurring_bills,
            expected_income_schedule=expected_income_schedule,
            upcoming_bills=upcoming_bills,
            weekly_spend_override=weekly_spend_override,
            active_recurring_override=cached_recurring,
            low_balance_buffer=low_balance_buffer,
            include_full_trajectories=include_full_trajectories,
            **spec_copy,
        )
        results.append(res)

    ranked = sorted(
        results,
        key=lambda r: (
            1 if r["modified_summary"]["zero_balance_projected"] else 0,
            RISK_SEVERITY_ORDER[r["modified_summary"]["risk_level"]],
            -float(r["modified_summary"]["min_projected_balance_inr"]),
            -float(r["modified_summary"]["ending_balance_inr"]),
            r["scenario_name"],
        ),
    )

    leaderboard = []
    for rank_idx, r in enumerate(ranked, start=1):
        c = r["comparison"]
        ms = r["modified_summary"]
        leaderboard.append({
            "rank": rank_idx,
            "scenario_name": r["scenario_name"],
            "zero_balance_outcome": c["zero_balance_outcome"],
            "modified_zbd": ms["zero_balance_day"] or "None (Safe)",
            "runway_delta_days": c["days_of_runway_delta"],
            "min_bal_inr": ms["min_projected_balance_inr"],
            "end_bal_inr": ms["ending_balance_inr"],
            "end_bal_delta_inr": c["ending_balance_delta_inr"],
            "net_savings_impact_inr": c["net_savings_impact_inr"],
            "risk_transition": c["risk_transition"],
        })

    return {
        "as_of_date": results[0]["as_of_date"],
        "horizon_days": int(horizon_days),
        "baseline_summary": results[0]["baseline_summary"],
        "scenario_count": len(results),
        "leaderboard": leaderboard,
        "scenarios": {r["scenario_name"]: r for r in results},
    }


def solve_required_weekly_cut_to_avoid_zero(
    df_transactions: pd.DataFrame | None = None,
    current_balance: float = 0.0,
    target_min_balance_inr: float = 0.0,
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
    """Deterministic binary-search goal-solver with single-pass recurring caching:
    finds the minimum weekly variable Household Consumption cut needed to keep
    projected end-of-day balance >= `target_min_balance_inr` across the horizon.
    """
    if not np.isfinite(target_min_balance_inr) or float(target_min_balance_inr) < 0:
        raise ValueError("`target_min_balance_inr` must be a non-negative finite number.")
    target_min = round(float(target_min_balance_inr), 2)

    df_tx = _resolve_transactions(df_transactions)
    as_of_ts = _resolve_as_of_timestamp(df_tx, as_of_date)
    cached_recurring = _resolve_cached_recurring(
        df_tx=df_tx,
        as_of_ts=as_of_ts,
        use_detected_recurring_bills=use_detected_recurring_bills,
        active_recurring_override=active_recurring_override,
    )

    common_kwargs = dict(
        df_transactions=df_tx,
        current_balance=current_balance,
        as_of_date=as_of_ts,
        horizon_days=horizon_days,
        allocation_method=allocation_method,
        include_financial_commitments=include_financial_commitments,
        use_historical_income_if_none=use_historical_income_if_none,
        use_detected_recurring_bills=use_detected_recurring_bills,
        expected_income_schedule=expected_income_schedule,
        upcoming_bills=upcoming_bills,
        weekly_spend_override=weekly_spend_override,
        active_recurring_override=cached_recurring,
        low_balance_buffer=low_balance_buffer,
        include_full_trajectories=False,
    )

    base_check = run_what_if_scenario(scenario_name="Baseline Check", **common_kwargs)
    base_weekly = float(base_check["modifications_applied"]["weekly_budget_resolution"]["baseline_weekly_inr"])
    base_min = float(base_check["baseline_summary"]["min_projected_balance_inr"])

    if base_min >= target_min - 1e-9:
        return {
            "already_meets_target": True,
            "feasible_via_variable_spend_only": True,
            "target_min_balance_inr": target_min,
            "baseline_weekly_inr": base_weekly,
            "required_weekly_spend_inr": base_weekly,
            "required_weekly_cut_inr": 0.0,
            "required_weekly_cut_pct": 0.0,
            "baseline_min_balance_inr": base_min,
            "achieved_min_balance_inr": base_min,
            "remaining_shortfall_at_zero_spend_inr": 0.0,
            "recommendation": (
                f"Baseline already stays at or above ₹{target_min:,.2f} "
                f"(minimum projected balance ₹{base_min:,.2f} across {horizon_days} days); no weekly cut required."
            ),
        }

    zero_check = run_what_if_scenario(
        scenario_name="Zero Variable Spend Floor",
        target_weekly_spend_inr=0.0,
        **common_kwargs,
    )
    zero_min = float(zero_check["modified_summary"]["min_projected_balance_inr"])

    if zero_min < target_min - 1e-9:
        shortfall = round(target_min - zero_min, 2)
        return {
            "already_meets_target": False,
            "feasible_via_variable_spend_only": False,
            "target_min_balance_inr": target_min,
            "baseline_weekly_inr": base_weekly,
            "required_weekly_spend_inr": None,
            "required_weekly_cut_inr": None,
            "required_weekly_cut_pct": None,
            "baseline_min_balance_inr": base_min,
            "achieved_min_balance_inr": zero_min,
            "remaining_shortfall_at_zero_spend_inr": shortfall,
            "recommendation": (
                f"Variable spending cuts alone cannot reach ₹{target_min:,.2f}: even at ₹0.00/week "
                f"variable consumption, minimum projected balance is ₹{zero_min:,.2f} "
                f"(remaining shortfall ₹{shortfall:,.2f}). Consider pausing/reducing scheduled commitments, "
                f"adding ₹{shortfall:,.2f} starting buffer, or confirming earlier income."
            ),
        }

    lo = 0.0
    hi = base_weekly
    for _ in range(36):
        mid = round((lo + hi) / 2.0, 2)
        if mid == lo or mid == hi:
            break
        probe = run_what_if_scenario(
            scenario_name="Goal Probe",
            target_weekly_spend_inr=mid,
            **common_kwargs,
        )
        if float(probe["modified_summary"]["min_projected_balance_inr"]) >= target_min - 1e-9:
            lo = mid
        else:
            hi = mid

    final_sol = run_what_if_scenario(
        scenario_name="Solved Minimum Cut",
        target_weekly_spend_inr=lo,
        **common_kwargs,
    )
    achieved_min = float(final_sol["modified_summary"]["min_projected_balance_inr"])
    req_cut = round(max(0.0, base_weekly - lo), 2)
    req_cut_pct = round((req_cut / base_weekly) * 100.0, 2) if base_weekly > 0 else 0.0

    return {
        "already_meets_target": False,
        "feasible_via_variable_spend_only": True,
        "target_min_balance_inr": target_min,
        "baseline_weekly_inr": base_weekly,
        "required_weekly_spend_inr": lo,
        "required_weekly_cut_inr": req_cut,
        "required_weekly_cut_pct": req_cut_pct,
        "baseline_min_balance_inr": base_min,
        "achieved_min_balance_inr": achieved_min,
        "remaining_shortfall_at_zero_spend_inr": 0.0,
        "recommendation": (
            f"Reduce variable weekly household spending by ₹{req_cut:,.2f}/week ({req_cut_pct:.1f}%) "
            f"from ₹{base_weekly:,.2f} to ₹{lo:,.2f}/week to keep projected balance >= ₹{target_min:,.2f} "
            f"(minimum projected balance becomes ₹{achieved_min:,.2f} across {horizon_days} days)."
        ),
    }
