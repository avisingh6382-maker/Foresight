"""ForeSight Cash-Flow Intelligence Package (`src.cashflow`)."""

from src.cashflow.zero_balance_predictor import (
    DEFAULT_ALLOCATION_METHOD,
    DEFAULT_LOW_BALANCE_BUFFER_INR,
    SAFE_HORIZON_MESSAGE,
    build_cashflow_inputs,
    compute_causal_daily_weights,
    estimate_historical_income_schedule,
    predict_zero_balance_day,
    project_daily_variable_spend,
    simulate_daily_cashflow,
)

__all__ = [
    "DEFAULT_ALLOCATION_METHOD",
    "DEFAULT_LOW_BALANCE_BUFFER_INR",
    "SAFE_HORIZON_MESSAGE",
    "build_cashflow_inputs",
    "compute_causal_daily_weights",
    "estimate_historical_income_schedule",
    "predict_zero_balance_day",
    "project_daily_variable_spend",
    "simulate_daily_cashflow",
]
