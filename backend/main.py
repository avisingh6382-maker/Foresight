"""ForeSight FastAPI REST API Entrypoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.services import ForeSightEngine

app = FastAPI(
    title="FORESIGHT — AI-Powered Personal Finance Intelligence API",
    version="1.0.0",
    description="Unified FastAPI inference and analytics service for ForeSight ML models and cash-flow engines.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = ForeSightEngine()


class ClassifyItem(BaseModel):
    note: str = Field(..., min_length=1)
    amount: float = Field(..., gt=0)
    mode: str = "Cash"
    date: str | None = None
    day_of_week: int | None = None
    month: int | None = None


class ClassifyRequest(BaseModel):
    items: list[ClassifyItem]


class FeedbackRequest(BaseModel):
    note: str
    amount: float
    mode: str = "Cash"
    day_of_week: int = 2
    month: int = 9
    predicted_category: str
    corrected_category: str


class ClusterPredictRequest(BaseModel):
    total_spending_inr: float = Field(..., ge=0)
    tx_count: int = Field(..., ge=1)
    weekend_ratio: float = Field(..., ge=0.0, le=1.0)


class ZeroBalanceRequest(BaseModel):
    current_balance: float = 15000.0
    as_of_date: str | None = None
    horizon_days: int = Field(45, ge=7, le=180)
    allocation_method: str = "uniform"
    include_financial_commitments: bool = True
    use_historical_income_if_none: bool = True
    use_detected_recurring_bills: bool = True
    expected_income_schedule: list[dict[str, Any]] | None = None
    upcoming_bills: list[dict[str, Any]] | None = None
    weekly_spend_override: float | None = None
    low_balance_buffer: float = Field(5000.0, ge=0.0)


class WhatIfRequest(BaseModel):
    scenario_name: str = "Custom Plan"
    current_balance: float = 5000.0
    as_of_date: str | None = None
    horizon_days: int = Field(45, ge=7, le=180)
    include_financial_commitments: bool = True
    low_balance_buffer: float = Field(5000.0, ge=0.0)
    category_pct_adjustments: dict[str, float] | None = None
    overall_weekly_pct_adjustment: float | None = None
    paused_recurring_merchants: list[str] | None = None
    extra_bill_events: list[dict[str, Any]] | None = None
    extra_income_events: list[dict[str, Any]] | None = None
    income_pct_adjustment: float | None = None
    income_amount_adjustment: float | None = None
    balance_delta_inr: float = 0.0
    modified_include_financial_commitments: bool | None = None


class AddTransactionRequest(BaseModel):
    date: str
    amount: float = Field(..., gt=0)
    note: str = Field(..., min_length=1)
    category: str = "Other"
    subcategory: str = "Unknown"
    mode: str = "Cash"
    type: str = "Expense"


class AnomalyReviewRequest(BaseModel):
    tx_id: str
    status: str


class ToggleMerchantRequest(BaseModel):
    merchant_key: str


class DismissNudgeRequest(BaseModel):
    nudge_id: str


class GoalSolveRequest(BaseModel):
    current_balance: float = 5000.0
    target_min_balance_inr: float = Field(0.0, ge=0.0)
    as_of_date: str | None = None
    horizon_days: int = Field(45, ge=7, le=180)
    include_financial_commitments: bool = True
    low_balance_buffer: float = Field(5000.0, ge=0.0)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return engine.get_health()


@app.get("/api/overview")
def overview(
    as_of_date: str | None = None,
    months: int = Query(18, ge=3, le=48),
) -> dict[str, Any]:
    return engine.get_overview(as_of_date=as_of_date, months=months)


@app.get("/api/transactions")
def list_transactions(
    search: str = "",
    scope: str = "all",
    category: str = "all",
    mode: str = "all",
    start_date: str | None = None,
    end_date: str | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=5, le=100),
) -> dict[str, Any]:
    return engine.get_transactions(
        search=search,
        scope=scope,
        category=category,
        mode=mode,
        start_date=start_date,
        end_date=end_date,
        page=page,
        page_size=page_size,
    )


@app.post("/api/transactions/classify")
def classify_transactions(req: ClassifyRequest) -> dict[str, Any]:
    try:
        return engine.classify_transactions([item.model_dump() for item in req.items])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/transactions/feedback")
def submit_feedback(req: FeedbackRequest) -> dict[str, Any]:
    try:
        return engine.record_feedback(req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/transactions/import")
async def import_transactions(
    file: UploadFile = File(...),
    activate: bool = Query(True),
) -> dict[str, Any]:
    try:
        raw_bytes = await file.read()
        csv_text = raw_bytes.decode("utf-8-sig")
        return engine.import_csv(csv_text, activate=activate)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc


@app.post("/api/transactions/add")
def add_transaction(req: AddTransactionRequest) -> dict[str, Any]:
    try:
        return engine.add_transaction(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/transactions/reset")
def reset_transactions() -> dict[str, Any]:
    return engine.reset_dataset()


@app.post("/api/anomalies/review")
def review_anomaly(req: AnomalyReviewRequest) -> dict[str, Any]:
    try:
        return engine.review_anomaly(req.tx_id, req.status)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/recurring/toggle-canceled")
def toggle_recurring_canceled(req: ToggleMerchantRequest) -> dict[str, Any]:
    return engine.toggle_canceled_merchant(req.merchant_key)


@app.post("/api/nudges/dismiss")
def dismiss_nudge(req: DismissNudgeRequest) -> dict[str, Any]:
    return engine.dismiss_nudge(req.nudge_id)


@app.post("/api/nudges/reset-dismissed")
def reset_dismissed_nudges() -> dict[str, Any]:
    return engine.reset_dismissed_nudges()


@app.get("/api/analytics/summary")
def analytics_summary(as_of_date: str | None = None) -> dict[str, Any]:
    return engine.get_analytics_summary(as_of_date=as_of_date)


@app.get("/api/forecast")
def forecast(
    as_of_date: str | None = None,
    horizon_months: int = Query(3, ge=1, le=6),
) -> dict[str, Any]:
    return engine.get_forecasts(as_of_date=as_of_date, horizon_months=horizon_months)


@app.get("/api/clusters/analyse")
def clusters_analyse(as_of_date: str | None = None) -> dict[str, Any]:
    return engine.get_clusters(as_of_date=as_of_date)


@app.post("/api/clusters/predict")
def clusters_predict(req: ClusterPredictRequest) -> dict[str, Any]:
    try:
        return engine.predict_monthly_cluster(
            total_spending_inr=req.total_spending_inr,
            tx_count=req.tx_count,
            weekend_ratio=req.weekend_ratio,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/recurring")
def recurring(as_of_date: str | None = None, status: str = "all") -> dict[str, Any]:
    return engine.get_recurring(as_of_date=as_of_date, status_filter=status)


@app.get("/api/nudges")
def nudges(
    as_of_date: str | None = None,
    min_evidence: str = "Weak",
    monthly_budget_inr: float | None = None,
) -> dict[str, Any]:
    return engine.get_nudges(
        as_of_date=as_of_date,
        min_evidence=min_evidence,
        monthly_budget_inr=monthly_budget_inr,
    )


@app.post("/api/cashflow/zero-balance")
def zero_balance(req: ZeroBalanceRequest) -> dict[str, Any]:
    try:
        return engine.run_zero_balance(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/planner/baselines")
def planner_baselines(as_of_date: str | None = None) -> dict[str, Any]:
    return engine.get_what_if_baselines(as_of_date=as_of_date)


@app.post("/api/planner/what-if")
def planner_what_if(req: WhatIfRequest) -> dict[str, Any]:
    try:
        return engine.run_what_if(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/planner/goal-solve")
def planner_goal_solve(req: GoalSolveRequest) -> dict[str, Any]:
    try:
        return engine.solve_what_if_goal(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


_FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    _ASSETS_DIR = _FRONTEND_DIST / "assets"
    if _ASSETS_DIR.exists():
        app.mount("/assets", StaticFiles(directory=str(_ASSETS_DIR)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        candidate = _FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_FRONTEND_DIST / "index.html"))
