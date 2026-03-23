"""
orchestrator.py
OrchestratorAgent — coordinate all specialist agents.

If USE_AGENTIC=true, delegates to AgenticOrchestratorAgent (LLM-driven).
Otherwise, uses the deterministic pipeline below.
"""

import sys
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.data_collection import DataCollectionAgent, InsufficientDataError
from agents.financial_scoring import FinancialScoringAgent
from agents.alternative_data import AlternativeDataAgent
from agents.risk_decision import RiskDecisionAgent
from agents.explainability import ExplainabilityAgent
from agents.bias_fairness import BiasFairnessAgent

USE_AGENTIC = os.getenv("USE_AGENTIC", "true").lower() in ("true", "1", "yes")


def OrchestratorAgent():
    """Factory: returns agentic or legacy orchestrator based on USE_AGENTIC flag."""
    if USE_AGENTIC:
        try:
            from agents.agentic_orchestrator import AgenticOrchestratorAgent
            print("[orchestrator] Agentic mode: using AgenticOrchestratorAgent (LLM-driven)")
            return AgenticOrchestratorAgent()
        except Exception as e:
            print(f"[orchestrator] WARNING: Agentic mode failed ({e}), falling back to legacy pipeline.")

    print("[orchestrator] Legacy mode: using LegacyOrchestratorAgent (no LLM)")
    return LegacyOrchestratorAgent()


class LegacyOrchestratorAgent:
    """Deterministic pipeline — no LLM calls."""

    def __init__(self):
        self.data_agent = DataCollectionAgent()
        self.financial_agent = FinancialScoringAgent()
        self.alternative_agent = AlternativeDataAgent()
        self.risk_agent = RiskDecisionAgent()
        self.explain_agent = ExplainabilityAgent()
        self.fairness_agent = BiasFairnessAgent()

    def run(self, borrower_id: str) -> dict:
        """Full pipeline for pre-defined persona."""
        try:
            data = self.data_agent.run(borrower_id)
        except (InsufficientDataError, ValueError) as e:
            return {"error": str(e), "borrower_id": borrower_id}
        return self._execute_pipeline(borrower_id, data)

    def run_custom(self, custom_data: dict) -> dict:
        """Full pipeline for user-provided data."""
        try:
            data = self.data_agent.run_custom(custom_data)
        except InsufficientDataError as e:
            return {"error": str(e), "borrower_id": "custom_user"}
        return self._execute_pipeline("custom_user", data)

    def _execute_pipeline(self, borrower_id: str, data: dict) -> dict:
        start_time = time.time()
        agent_pipeline = []

        agent_pipeline.append({"agent": "DataCollectionAgent", "status": "done",
            "output": f"Completeness: {data['data_completeness']:.0%}"})

        # Financial + Alternative scoring (parallel)
        def run_financial():
            return self.financial_agent.run(data["bank_data"])
        def run_alternative():
            return self.alternative_agent.run(
                data["utility_data"], data["mobile_data"],
                has_bank_data=data["bank_data"] is not None,
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            f_financial = executor.submit(run_financial)
            f_alternative = executor.submit(run_alternative)
            financial_result = f_financial.result()
            alternative_result = f_alternative.result()

        agent_pipeline.append({"agent": "FinancialScoringAgent", "status": "done",
            "output": f"Score: {financial_result['financial_score']}"})
        agent_pipeline.append({"agent": "AlternativeDataAgent", "status": "done",
            "output": f"Score: {alternative_result['alternative_score']}"})

        # Risk Decision
        risk_result = self.risk_agent.run(
            financial_score=financial_result["financial_score"],
            alternative_score=alternative_result["alternative_score"],
            is_underbanked=financial_result["is_underbanked"],
        )
        agent_pipeline.append({"agent": "RiskDecisionAgent", "status": "done",
            "output": f"{risk_result['decision']} | Score: {risk_result['composite_score']}"})

        # Explainability + Fairness (parallel)
        def run_explain():
            return self.explain_agent.run(
                borrower_name=data["name"], features=financial_result["features"],
                shap_summary=financial_result["shap_summary"],
                composite_score=risk_result["composite_score"],
                financial_score=financial_result["financial_score"],
                alternative_score=alternative_result["alternative_score"],
                decision=risk_result["decision"], risk_tier=risk_result["risk_tier"],
                is_underbanked=financial_result["is_underbanked"],
            )
        def run_fairness():
            return self.fairness_agent.run(
                decision=risk_result["decision"],
                composite_score=risk_result["composite_score"],
                profile=data.get("profile", {}),
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            f_explain = executor.submit(run_explain)
            f_fairness = executor.submit(run_fairness)
            explain_result = f_explain.result()
            fairness_result = f_fairness.result()

        agent_pipeline.append({"agent": "ExplainabilityAgent", "status": "done",
            "output": f"Report: {len(explain_result['report'])} chars"})
        agent_pipeline.append({"agent": "BiasFairnessAgent", "status": "done",
            "output": f"Bias: {fairness_result['bias_detected']}"})

        # Override logic
        final_decision = risk_result["decision"]
        confidence = risk_result["confidence"]
        if fairness_result["bias_detected"] or confidence < 0.70:
            if final_decision == "APPROVE":
                final_decision = "ESCALATE"
                agent_pipeline.append({
                    "agent": "OrchestratorAgent", "status": "override",
                    "output": f"APPROVE->ESCALATE (bias={fairness_result['bias_detected']}, conf={confidence:.2f})",
                })

        return {
            "borrower_id": borrower_id,
            "borrower_name": data["name"],
            "scenario": data["scenario"],
            "composite_score": risk_result["composite_score"],
            "risk_tier": risk_result["risk_tier"],
            "decision": final_decision,
            "credit_limit": risk_result["credit_limit"],
            "interest_rate_range": risk_result["interest_rate_range"],
            "financial_score": financial_result["financial_score"],
            "alternative_score": alternative_result["alternative_score"],
            "is_underbanked": financial_result["is_underbanked"],
            "key_strengths": explain_result["key_strengths"],
            "key_concerns": explain_result["key_concerns"],
            "report": explain_result["report"],
            "report_id": explain_result.get("report_id"),
            "generated_at": explain_result.get("generated_at"),
            "next_steps": explain_result.get("next_steps", []),
            "bias_detected": fairness_result["bias_detected"],
            "fairness_metrics": fairness_result["fairness_metrics"],
            "processing_time_ms": int((time.time() - start_time) * 1000),
            "data_completeness": data["data_completeness"],
            "shap_summary": explain_result["shap_summary"],
            "score_breakdown": risk_result["score_breakdown"],
            "alternative_signals": alternative_result["signals"],
            "agent_pipeline": agent_pipeline,
            "confidence": confidence,
            "anomalies": data.get("anomalies", []),
        }

