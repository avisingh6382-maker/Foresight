"""
ForeSight — Feature 7: Recurring Payment Detection Module
Explainable rule-based + statistical recurrence scoring engine.
"""

import re
import numpy as np
import pandas as pd

GENERIC_TOKENS = {"no note", "unknown", "nan", "none", "na", "n/a", ""}

SERVICE_LEVEL_CATEGORIES = {
    "subscription", "maid", "rent", "cook", "recurring deposit",
    "public provident fund", "money transfer"
}

CYCLE_NOISE_REGEX = re.compile(
    r"\b(emi\s*\d+|1\s*month\s*subscription|monthly|bill|payment|installment|instalment|recharge\s*wfh)\b",
    flags=re.IGNORECASE
)

CADENCE_SPECS = {
    "Weekly":      {"days": 7.0,    "months": None, "exact_range": (5, 9),     "skip_range": (12, 16)},
    "Fortnightly": {"days": 14.0,   "months": None, "exact_range": (11, 17),   "skip_range": (25, 31)},
    "Monthly":     {"days": 30.44,  "months": 1,    "exact_range": (24, 37),   "skip_range": (52, 69)},
    "Quarterly":   {"days": 91.31,  "months": 3,    "exact_range": (75, 108),  "skip_range": (165, 200)},
    "Half-Yearly": {"days": 182.62, "months": 6,    "exact_range": (162, 205), "skip_range": (340, 390)},
    "Annually":    {"days": 365.25, "months": 12,   "exact_range": (340, 390), "skip_range": (700, 760)},
}

MONTHLY_MULTIPLIER = {
    "Weekly": 52.0 / 12.0,
    "Fortnightly": 26.0 / 12.0,
    "Monthly": 1.0,
    "Quarterly": 1.0 / 3.0,
    "Half-Yearly": 1.0 / 6.0,
    "Annually": 1.0 / 12.0,
}

ROUTINE_NON_RECURRING_CATEGORIES = {"food", "transportation", "apparel", "beauty", "gift", "festivals"}
ROUTINE_NON_RECURRING_SUBS = {
    "milk", "tea", "snacks", "eggs", "lunch", "dinner", "breakfast", "grocery",
    "kirana", "auto", "train", "bus", "laundry", "vegetables", "fruits", "pocket money"
}
DIGITAL_MODES = {"saving bank account 1", "saving bank account 2", "credit card", "debit card"}
OBLIGATION_KEYWORDS = (
    "tax", "insurance", "rent", "subscription", "emi", "broadband",
    "internet", "electricity", "sip", "deposit", "ppf", "lic", "fee"
)


def normalize_text(text: str) -> str:
    if pd.isna(text):
        return ""
    s = str(text).strip().lower()
    if s in GENERIC_TOKENS:
        return ""
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return "" if s in GENERIC_TOKENS else s


def token_jaccard(a: str, b: str) -> float:
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def build_merchant_groups(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.copy()
    df["Cat_Norm"] = df["Category_Clean"].map(normalize_text)
    df["Sub_Norm"] = df["Subcategory_Clean"].map(normalize_text)
    df["Note_Norm"] = df["Note_Clean"].map(normalize_text)

    is_dedicated_fund = df["Cat_Norm"].str.contains(
        r"mutual fund|small cap|provident fund|recurring deposit|fixed deposit|share market|saving bank",
        regex=True
    )

    raw_keys, is_service_bucket = [], []
    for cat, sub, note, is_fund in zip(df["Cat_Norm"], df["Sub_Norm"], df["Note_Norm"], is_dedicated_fund):
        if is_fund or cat in SERVICE_LEVEL_CATEGORIES:
            is_service_bucket.append(True)
            if sub:
                if "booster" in note or "top up" in note or "topup" in note:
                    raw_keys.append(f"{cat} | {sub} | data booster")
                else:
                    raw_keys.append(f"{cat} | {sub}")
            else:
                raw_keys.append(cat)
        else:
            is_service_bucket.append(False)
            note_clean_stem = CYCLE_NOISE_REGEX.sub("", note).strip()
            note_clean_stem = re.sub(r"\s+", " ", note_clean_stem).strip()
            if sub and note_clean_stem:
                raw_keys.append(f"{cat} | {sub} | {note_clean_stem}")
            elif sub:
                raw_keys.append(f"{cat} | {sub}")
            elif note_clean_stem:
                raw_keys.append(f"{cat} | {note_clean_stem}")
            else:
                raw_keys.append(cat)

    df["Entity_Key_Raw"] = raw_keys
    df["Is_Service_Bucket"] = is_service_bucket

    canonical_map = {}
    for (_, _), grp in df.groupby(["Cat_Norm", "Sub_Norm"]):
        unique_keys = grp["Entity_Key_Raw"].value_counts().index.tolist()
        reps = []
        for k in unique_keys:
            parts = k.split(" | ")
            if len(parts) < 3:
                canonical_map[k] = k
                continue
            note_part = parts[2]
            matched = next((r for r in reps if token_jaccard(note_part, r.split(" | ")[2]) >= 0.65), None)
            if matched is not None:
                canonical_map[k] = matched
            else:
                reps.append(k)
                canonical_map[k] = k

    df["Entity_Key_Merged"] = df["Entity_Key_Raw"].map(canonical_map)

    final_keys = df["Entity_Key_Merged"].copy()
    for key, idx in df.groupby("Entity_Key_Merged").groups.items():
        sub_df = df.loc[idx]
        if not bool(sub_df["Is_Service_Bucket"].iloc[0]) or len(sub_df) < 6:
            continue
        amts = sub_df["Amount"].values
        if amts.max() / max(amts.min(), 1e-9) < 4.0:
            continue

        order = np.argsort(amts)
        sorted_amts = amts[order]
        ratios = sorted_amts[1:] / np.maximum(sorted_amts[:-1], 1e-9)
        split_points = np.where(ratios >= 2.5)[0]
        if len(split_points) == 0:
            continue

        cluster_ids = np.zeros(len(sorted_amts), dtype=int)
        for sp in split_points:
            cluster_ids[sp + 1:] += 1

        orig_indices = sub_df.index.values[order]
        for cid in np.unique(cluster_ids):
            c_idx = orig_indices[cluster_ids == cid]
            c_med = int(round(np.median(df.loc[c_idx, "Amount"])))
            final_keys.loc[c_idx] = f"{key} [~₹{c_med}]"

    df["Merchant_Key"] = final_keys

    def prettify_key(k: str) -> str:
        parts = [p.strip() for p in k.split(" | ")]
        if len(parts) >= 2 and parts[0] in {"subscription", "other"}:
            parts = parts[1:]
        return " — ".join(p.title() if not p.startswith("[") else p for p in parts)

    df["Merchant_Name"] = df["Merchant_Key"].map(prettify_key)
    return df


def compute_amount_metrics(amounts: np.ndarray) -> dict:
    amounts = np.asarray(amounts, dtype=float)
    n = len(amounts)
    mean_amt = float(np.mean(amounts))
    median_amt = float(np.median(amounts))
    std_amt = float(np.std(amounts, ddof=0)) if n > 1 else 0.0
    cv = std_amt / mean_amt if mean_amt > 0 else 0.0

    price_change_detected = False
    effective_cv = cv
    if n >= 4:
        rel_steps = np.abs(np.diff(amounts)) / np.maximum(amounts[:-1], 1e-9)
        large_jumps = int((rel_steps > 0.10).sum())
        small_step_share = float((rel_steps <= 0.06).mean())
        if 1 <= large_jumps <= 2 and small_step_share >= 0.65 and cv > 0.08:
            price_change_detected = True
            effective_cv = min(cv, float(np.median(rel_steps)) + 0.04)

    if effective_cv <= 0.02:
        band = "Fixed"
    elif effective_cv <= 0.10:
        band = "Highly Consistent"
    elif effective_cv <= 0.25:
        band = "Moderately Variable"
    else:
        band = "Highly Variable"

    return {
        "Amount_Mean": round(mean_amt, 2),
        "Amount_Median": round(median_amt, 2),
        "Amount_Min": round(float(np.min(amounts)), 2),
        "Amount_Max": round(float(np.max(amounts)), 2),
        "Amount_CV": round(cv, 4),
        "Effective_CV": round(effective_cv, 4),
        "Price_Change_Detected": price_change_detected,
        "Amount_Band": band,
    }


def circular_dom_concentration(dates) -> float:
    days = np.array([d.day for d in dates], dtype=float)
    angles = 2.0 * np.pi * (days - 1.0) / 30.4375
    return float(np.sqrt(np.mean(np.cos(angles)) ** 2 + np.mean(np.sin(angles)) ** 2))


def circular_dow_concentration(dates) -> float:
    dows = np.array([d.weekday() for d in dates], dtype=float)
    angles = 2.0 * np.pi * dows / 7.0
    return float(np.sqrt(np.mean(np.cos(angles)) ** 2 + np.mean(np.sin(angles)) ** 2))


def analyze_intervals(dates_series: pd.Series) -> dict:
    raw_count = len(dates_series)
    unique_dates = list(pd.DatetimeIndex(pd.to_datetime(dates_series).dt.normalize().unique()).sort_values())
    n_unique = len(unique_dates)
    same_day_ratio = 1.0 - (n_unique / raw_count) if raw_count > 0 else 0.0

    if n_unique < 2:
        return {
            "Unique_Date_Count": n_unique, "Same_Day_Ratio": round(same_day_ratio, 3),
            "Span_Days": 0, "Median_Gap_Days": np.nan, "Gap_IQR_Days": np.nan,
            "Detected_Frequency": "Insufficient Data", "Expected_Period_Days": np.nan,
            "Exact_Match_Rate": 0.0, "Skip_Match_Rate": 0.0, "Cadence_Fit_Ratio": 0.0,
            "Calendar_Alignment": 0.0, "Is_Daily_Habit": False,
        }

    gaps = np.array([(unique_dates[i + 1] - unique_dates[i]).days for i in range(n_unique - 1)], dtype=float)
    ym = np.array([d.year * 12 + d.month for d in unique_dates], dtype=int)
    month_diffs = np.diff(ym)
    span_days = int((unique_dates[-1] - unique_dates[0]).days)
    median_gap = float(np.median(gaps))
    gap_iqr = float(np.percentile(gaps, 75) - np.percentile(gaps, 25))

    if (median_gap < 4.5) or (float((gaps <= 3).mean()) >= 0.40):
        return {
            "Unique_Date_Count": n_unique, "Same_Day_Ratio": round(same_day_ratio, 3),
            "Span_Days": span_days, "Median_Gap_Days": round(median_gap, 2),
            "Gap_IQR_Days": round(gap_iqr, 2), "Detected_Frequency": "Daily / Frequent Habit",
            "Expected_Period_Days": np.nan, "Exact_Match_Rate": 0.0, "Skip_Match_Rate": 0.0,
            "Cadence_Fit_Ratio": 0.0, "Calendar_Alignment": 0.0, "Is_Daily_Habit": True,
        }

    best_freq, best_score, best_stats = "Irregular", -1.0, (0.0, 0.0, 0.0, np.nan)
    for freq, spec in CADENCE_SPECS.items():
        lo, hi = spec["exact_range"]
        slo, shi = spec["skip_range"]
        m_target = spec["months"]

        if m_target is None:
            exact_mask = (gaps >= lo) & (gaps <= hi)
            skip_mask = (~exact_mask) & (gaps >= slo) & (gaps <= shi)
        else:
            exact_mask = ((gaps >= lo) & (gaps <= hi)) | (
                (month_diffs == m_target) & (gaps >= lo - 6) & (gaps <= hi + 6)
            )
            skip_mask = (~exact_mask) & (
                ((gaps >= slo) & (gaps <= shi)) |
                ((month_diffs == 2 * m_target) & (gaps >= slo - 8) & (gaps <= shi + 8))
            )

        exact_rate = float(exact_mask.mean())
        skip_rate = float(skip_mask.mean())
        if exact_rate < 0.35:
            continue

        rel_med_err = abs(median_gap - spec["days"]) / spec["days"]
        if rel_med_err > 0.45 and exact_rate < 0.60:
            continue

        fit_ratio = min(1.0, exact_rate + 0.65 * min(skip_rate, 0.35))
        rank_score = fit_ratio - 0.12 * min(rel_med_err, 1.0)
        if rank_score > best_score:
            best_score = rank_score
            best_freq = freq
            best_stats = (exact_rate, skip_rate, fit_ratio, spec["days"])

    exact_rate, skip_rate, fit_ratio, exp_days = best_stats
    if best_freq in {"Weekly", "Fortnightly"}:
        cal_align = circular_dow_concentration(unique_dates)
    elif best_freq in {"Monthly", "Quarterly", "Half-Yearly", "Annually"}:
        cal_align = circular_dom_concentration(unique_dates)
    else:
        cal_align = 0.0

    return {
        "Unique_Date_Count": n_unique, "Same_Day_Ratio": round(same_day_ratio, 3),
        "Span_Days": span_days, "Median_Gap_Days": round(median_gap, 2),
        "Gap_IQR_Days": round(gap_iqr, 2), "Detected_Frequency": best_freq,
        "Expected_Period_Days": exp_days, "Exact_Match_Rate": round(exact_rate, 3),
        "Skip_Match_Rate": round(skip_rate, 3), "Cadence_Fit_Ratio": round(fit_ratio, 3),
        "Calendar_Alignment": round(cal_align, 3), "Is_Daily_Habit": False,
    }


def estimate_next_date(last_date: pd.Timestamp, frequency: str) -> pd.Timestamp:
    if pd.isna(last_date) or frequency not in CADENCE_SPECS:
        return pd.NaT
    months = CADENCE_SPECS[frequency]["months"]
    if months is not None:
        return last_date + pd.DateOffset(months=months)
    return last_date + pd.Timedelta(days=int(round(CADENCE_SPECS[frequency]["days"])))


def detect_recurring_payments(df_transactions: pd.DataFrame, as_of_date=None) -> pd.DataFrame:
    """
    Production recurring payment detector with 2-cycle obligation guard
    and calendar-aware Active vs. Historical status classification.
    """
    if df_transactions is None or len(df_transactions) == 0:
        return pd.DataFrame()

    df = df_transactions.copy()
    if "Tx_Date" in df.columns:
        df["Tx_Date"] = pd.to_datetime(df["Tx_Date"], errors="coerce").dt.normalize()
    else:
        df["Tx_Date"] = pd.to_datetime(df["Date"], format="mixed", dayfirst=True, errors="coerce").dt.normalize()

    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df = df[df["Tx_Date"].notna() & (df["Amount"] > 0)].copy()

    if "Income/Expense" in df.columns:
        df = df[df["Income/Expense"].isin(["Expense", "Transfer-Out"])].copy()

    if len(df) == 0:
        return pd.DataFrame()

    as_of_ts = pd.to_datetime(as_of_date).normalize() if as_of_date is not None else df["Tx_Date"].max()
    df = df[df["Tx_Date"] <= as_of_ts].copy()
    if len(df) == 0:
        return pd.DataFrame()

    for raw_c, clean_c, default_val in [
        ("Category", "Category_Clean", "Unknown"),
        ("Subcategory", "Subcategory_Clean", "Unknown"),
        ("Note", "Note_Clean", "No Note"),
        ("Mode", "Mode_Clean", "Unknown"),
    ]:
        if clean_c not in df.columns:
            src = df[raw_c] if raw_c in df.columns else pd.Series(default_val, index=df.index)
            df[clean_c] = src.fillna(default_val).astype(str).str.strip()

    if "Payment_Scope" not in df.columns:
        df["Payment_Scope"] = "Household Consumption"

    df = build_merchant_groups(df.sort_values("Tx_Date").reset_index(drop=True))

    results = []
    for key, grp in df.groupby("Merchant_Key"):
        grp = grp.sort_values("Tx_Date")
        tx_count = len(grp)
        merchant_name = grp["Merchant_Name"].iloc[0]
        scope = grp["Payment_Scope"].mode().iloc[0]
        cat_disp = grp["Category_Clean"].mode().iloc[0]
        sub_disp = grp["Subcategory_Clean"].mode().iloc[0]
        mode_disp = grp["Mode_Clean"].mode().iloc[0]
        cat_norm = grp["Cat_Norm"].iloc[0]
        sub_norm = grp["Sub_Norm"].iloc[0]
        first_dt = grp["Tx_Date"].min()
        last_dt = grp["Tx_Date"].max()
        days_since_last = int((as_of_ts - last_dt).days)

        amt_m = compute_amount_metrics(grp["Amount"].values)
        int_m = analyze_intervals(grp["Tx_Date"])
        freq = int_m["Detected_Frequency"]
        n_uniq = int_m["Unique_Date_Count"]

        if freq in {"Insufficient Data", "Daily / Frequent Habit", "Irregular"}:
            s_cadence = s_reg = s_amt = s_sup = s_ctx = routine_pen = total_score = 0.0
            label, is_rec, status = "Not Detected", False, "Not Recurring"
            next_dt, next_amt = pd.NaT, np.nan
            reason = (
                "Single transaction only" if n_uniq < 2 else
                "Rejected as high-frequency daily/routine habit" if int_m["Is_Daily_Habit"] else
                "No consistent recurring billing interval"
            )
        else:
            exp_days = int_m["Expected_Period_Days"]
            s_cadence = 30.0 * int_m["Cadence_Fit_Ratio"]
            iqr_ratio = min(1.0, int_m["Gap_IQR_Days"] / max(exp_days, 1.0))
            s_reg = (10.0 * max(0.0, 1.0 - 2.0 * iqr_ratio)) + (10.0 * int_m["Calendar_Alignment"])

            eff_cv = amt_m["Effective_CV"]
            if eff_cv <= 0.02:
                s_amt = 25.0
            elif eff_cv <= 0.10:
                s_amt = 25.0 - 50.0 * (eff_cv - 0.02)
            elif eff_cv <= 0.25:
                s_amt = 21.0 - 60.0 * (eff_cv - 0.10)
            elif eff_cv <= 0.50:
                s_amt = 12.0 - 36.0 * (eff_cv - 0.25)
            else:
                s_amt = max(0.0, 3.0 - 6.0 * (eff_cv - 0.50))

            if freq in {"Annually", "Half-Yearly"}:
                s_sup = {2: 9.0, 3: 13.0, 4: 15.0}.get(n_uniq, 15.0 if n_uniq > 4 else 0.0)
            elif freq == "Quarterly":
                s_sup = {2: 6.0, 3: 11.0, 4: 14.0}.get(n_uniq, 15.0 if n_uniq > 4 else 0.0)
            else:
                s_sup = {2: 4.0, 3: 10.0, 4: 13.0, 5: 14.0}.get(n_uniq, 15.0 if n_uniq > 5 else 0.0)

            digital_share = float(grp["Mode_Clean"].str.lower().isin(DIGITAL_MODES).mean())
            is_service = bool(grp["Is_Service_Bucket"].iloc[0])
            s_ctx = 5.0 * digital_share + (5.0 if is_service else 2.5)
            if int_m["Same_Day_Ratio"] > 0.20:
                s_ctx = max(0.0, s_ctx - 5.0)

            routine_pen = 0.0
            if (cat_norm in ROUTINE_NON_RECURRING_CATEGORIES) or (sub_norm in ROUTINE_NON_RECURRING_SUBS):
                routine_pen = 22.0 if digital_share < 0.5 else 14.0
                if eff_cv > 0.12 or int_m["Exact_Match_Rate"] < 0.65:
                    routine_pen += 12.0

            total_score = float(np.clip(s_cadence + s_reg + s_amt + s_sup + s_ctx - routine_pen, 0.0, 100.0))

            if total_score >= 75.0 and n_uniq >= 3:
                label = "Strong"
            elif total_score >= 55.0 and (n_uniq >= 3 or freq in {"Annually", "Half-Yearly"}):
                label = "Moderate"
            elif total_score >= 38.0 and n_uniq >= 2:
                label = "Weak"
            else:
                label = "Not Detected"

            # 2-Cycle Obligation Guard
            text_blob = f"{merchant_name} {cat_disp} {sub_disp}".lower()
            has_kw = any(kw in text_blob for kw in OBLIGATION_KEYWORDS)
            is_fin = (scope == "Financial Commitment / Transfer")
            is_routine = (cat_norm in ROUTINE_NON_RECURRING_CATEGORIES)
            downgraded_2c = False
            if n_uniq == 2 and label == "Moderate" and (is_routine or (not is_fin and not has_kw)):
                label = "Weak"
                downgraded_2c = True

            is_rec = label in {"Strong", "Moderate"}
            active_grace = max(15.0, exp_days + min(45.0, exp_days * 0.5))

            if is_rec:
                status = "Active" if days_since_last <= active_grace else "Likely Stopped / Historical"
                next_dt = estimate_next_date(last_dt, freq)
                next_amt = round(float(np.median(grp["Amount"].tail(3).values)), 2)
            else:
                status = "Weak / Unconfirmed" if label == "Weak" else "Not Recurring"
                next_dt, next_amt = pd.NaT, np.nan

            notes = [
                f"{n_uniq} cycles ({freq}, {int(round(int_m['Exact_Match_Rate']*100))}% exact gap match)",
                f"amount {amt_m['Amount_Band'].lower()} (median ₹{amt_m['Amount_Median']:,.0f}, eff CV {eff_cv:.2f})"
            ]
            if amt_m["Price_Change_Detected"]:
                notes.append("tariff/price step-change accommodated")
            if int_m["Skip_Match_Rate"] > 0:
                notes.append(f"{int(round(int_m['Skip_Match_Rate']*100))}% skipped-cycle gaps")
            if routine_pen > 0:
                notes.append(f"routine-category penalty (-{routine_pen:.0f})")
            if downgraded_2c:
                notes.append("downgraded (only 2 cycles, non-obligation)")
            reason = "; ".join(notes)

        results.append({
            "Merchant_Key": key, "Merchant_Name": merchant_name, "Payment_Scope": scope,
            "Category": cat_disp, "Subcategory": sub_disp, "Primary_Mode": mode_disp,
            "Tx_Count": tx_count, "Unique_Date_Count": n_uniq,
            "First_Payment_Date": first_dt, "Last_Payment_Date": last_dt, "Span_Days": int_m["Span_Days"],
            "Detected_Frequency": freq, "Expected_Period_Days": int_m["Expected_Period_Days"],
            "Median_Gap_Days": int_m["Median_Gap_Days"], "Exact_Match_Rate": int_m["Exact_Match_Rate"],
            "Skip_Match_Rate": int_m["Skip_Match_Rate"], "Cadence_Fit_Ratio": int_m["Cadence_Fit_Ratio"],
            "Calendar_Alignment": int_m["Calendar_Alignment"], "Amount_Median": amt_m["Amount_Median"],
            "Amount_Mean": amt_m["Amount_Mean"], "Amount_Min": amt_m["Amount_Min"],
            "Amount_Max": amt_m["Amount_Max"], "Amount_CV": amt_m["Amount_CV"],
            "Effective_CV": amt_m["Effective_CV"], "Price_Change_Detected": amt_m["Price_Change_Detected"],
            "Amount_Band": amt_m["Amount_Band"], "Score_Cadence": round(s_cadence, 1),
            "Score_Regularity": round(s_reg, 1), "Score_Amount": round(s_amt, 1),
            "Score_Support": round(s_sup, 1), "Score_Context": round(s_ctx, 1),
            "Routine_Penalty": round(routine_pen, 1), "Evidence_Score": round(total_score, 1),
            "Evidence_Label": label, "Is_Recurring": is_rec, "Status": status,
            "Expected_Next_Date": next_dt, "Expected_Next_Amount": next_amt,
            "Days_Since_Last": days_since_last, "Explanation": reason,
        })

    out_df = pd.DataFrame(results)
    return out_df.sort_values(
        ["Evidence_Score", "Unique_Date_Count", "Merchant_Key"],
        ascending=[False, False, True]
    ).reset_index(drop=True)
