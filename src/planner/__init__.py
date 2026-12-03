"""ForeSight Smart Financial What-If Planner Package (`src.planner`)."""

from src.planner.what_if_planner import (
    DEFAULT_CATEGORY_WINDOW_DAYS,
    P99_CAP_INR,
    RISK_SEVERITY_ORDER,
    build_what_if_scenario_inputs,
    compare_what_if_scenarios,
    compute_causal_category_baselines,
    resolve_modified_weekly_budget,
    run_what_if_scenario,
    solve_required_weekly_cut_to_avoid_zero,
)

__all__ = [
    "DEFAULT_CATEGORY_WINDOW_DAYS",
    "P99_CAP_INR",
    "RISK_SEVERITY_ORDER",
    "build_what_if_scenario_inputs",
    "compare_what_if_scenarios",
    "compute_causal_category_baselines",
    "resolve_modified_weekly_budget",
    "run_what_if_scenario",
    "solve_required_weekly_cut_to_avoid_zero",
]
