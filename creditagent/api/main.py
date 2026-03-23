"""
api/main.py — FastAPI credit assessment API.
"""

import sys
import os
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import time

from agents.orchestrator import OrchestratorAgent
from mock_data.personas import PERSONAS

app = FastAPI(
    title="CreditAgent API",
    description="AI Multi-Agent Credit Assessment System for SMEs",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Single orchestrator instance (model loaded once)
_orchestrator = None


def get_orchestrator():
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = OrchestratorAgent()
    return _orchestrator


# ── Request / Response models ────────────────────────────────────────────────

class AssessRequest(BaseModel):
    borrower_id: str


class CustomBankData(BaseModel):
    monthly_income: float = 30_000_000
    dti: float = 0.35
    on_time_rate: float = 0.85
    annual_inc: Optional[float] = None
    loan_amnt: float = 50_000_000
    revol_util: float = 0.40
    open_acc: int = 3
    pub_rec: int = 0
    delinq_2yrs: int = 0
    inq_last_6mths: int = 1
    mort_acc: int = 0
    int_rate: float = 12.0


class CustomUtilityData(BaseModel):
    on_time_rate: float = 0.85
    months_history: int = 24


class CustomMobileData(BaseModel):
    monthly_volume: float = 20_000_000
    consistency_score: float = 0.75


class CustomProfile(BaseModel):
    gender: str = "male"
    age_group: str = "25-35"
    region: str = "urban"
    employment_type: str = "employee"


class CustomAssessRequest(BaseModel):
    name: str = "Custom User"
    bank_data: Optional[CustomBankData] = None
    utility_data: Optional[CustomUtilityData] = None
    mobile_data: Optional[CustomMobileData] = None
    profile: CustomProfile = CustomProfile()
    has_bank_account: bool = True


class CreditAssessmentResult(BaseModel):
    borrower_id: str
    borrower_name: str
    scenario: Optional[str] = None
    composite_score: int
    risk_tier: str
    decision: str
    credit_limit: float
    interest_rate_range: str
    financial_score: int
    alternative_score: int
    is_underbanked: bool
    key_strengths: List[str]
    key_concerns: List[str]
    report: str
    report_id: Optional[str] = None
    generated_at: Optional[str] = None
    next_steps: List[str] = []
    bias_detected: bool
    fairness_metrics: Dict[str, Any]
    processing_time_ms: int
    data_completeness: float
    shap_summary: Dict[str, float]
    score_breakdown: Dict[str, Any]
    alternative_signals: Dict[str, Any]
    agent_pipeline: List[Dict[str, Any]]
    confidence: float
    anomalies: List[str] = []


class PersonaInfo(BaseModel):
    borrower_id: str
    name: str
    scenario: str
    expected_decision: str
    has_bank_data: bool


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "CreditAgent API"}


@app.get("/personas", response_model=List[PersonaInfo])
def list_personas():
    """List all available demo personas."""
    return [
        PersonaInfo(
            borrower_id=bid,
            name=p["name"],
            scenario=p["scenario"],
            expected_decision=p["expected_decision"],
            has_bank_data=p.get("bank_data") is not None,
        )
        for bid, p in PERSONAS.items()
    ]


@app.post("/assess", response_model=CreditAssessmentResult)
def assess(request: AssessRequest):
    """Run credit assessment for a pre-defined persona."""
    if request.borrower_id not in PERSONAS:
        raise HTTPException(
            status_code=404,
            detail=f"Borrower '{request.borrower_id}' not found. "
                   f"Available: {list(PERSONAS.keys())}",
        )

    orchestrator = get_orchestrator()
    try:
        result = orchestrator.run(request.borrower_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])
    return result


@app.post("/assess-custom", response_model=CreditAssessmentResult)
def assess_custom(request: CustomAssessRequest):
    """
    Run credit assessment for user-provided custom data.

    If has_bank_account=false, bank_data is ignored (thin-file assessment).
    At least one of: bank_data, utility_data, or mobile_data must be provided.
    """
    # Build persona-like dict from request
    custom_persona = {
        "name": request.name,
        "scenario": "Custom input assessment",
        "bank_data": None,
        "utility_data": None,
        "mobile_data": None,
        "profile": request.profile.model_dump(),
    }

    # Bank data
    if request.has_bank_account and request.bank_data:
        bd = request.bank_data.model_dump()
        if bd.get("annual_inc") is None:
            bd["annual_inc"] = bd["monthly_income"] * 12
        custom_persona["bank_data"] = bd

    # Utility data
    if request.utility_data:
        custom_persona["utility_data"] = request.utility_data.model_dump()

    # Mobile data
    if request.mobile_data:
        custom_persona["mobile_data"] = request.mobile_data.model_dump()

    # Validate: at least 1 data source
    has_any = any([
        custom_persona["bank_data"],
        custom_persona["utility_data"],
        custom_persona["mobile_data"],
    ])
    if not has_any:
        raise HTTPException(
            status_code=422,
            detail="At least one data source required (bank, utility, or mobile data)."
        )

    orchestrator = get_orchestrator()
    try:
        result = orchestrator.run_custom(custom_persona)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])
    return result


@app.get("/agent-info")
def agent_info():
    """Return info about the current orchestration mode."""
    from agents.orchestrator import USE_AGENTIC
    return {
        "agentic_mode": USE_AGENTIC,
        "architecture": "Smart-Execute (1 LLM call)" if USE_AGENTIC else "Legacy Pipeline (no LLM)",
        "llm_provider": os.getenv("LLM_PROVIDER", "gemini"),
    }
