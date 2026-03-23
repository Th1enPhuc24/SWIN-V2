"""
agentic_orchestrator.py
AgenticOrchestratorAgent — Smart-Execute architecture.

Architecture: ONLY 1 LLM API call per assessment.
  - PLAN step: Rule-based (instant, no API call)
  - EXECUTE step: Python calls all specialist tools (no API call)
  - SYNTHESIZE step: 1 LLM call — produces final decision + report

Primary LLM: Gemini 2.0 Flash — free tier
Fallback:    Groq (llama-3.3-70b) — free tier
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.data_collection import DataCollectionAgent, InsufficientDataError
from agents.financial_scoring import FinancialScoringAgent
from agents.alternative_data import AlternativeDataAgent
from agents.risk_decision import RiskDecisionAgent
from agents.explainability import ExplainabilityAgent
from agents.bias_fairness import BiasFairnessAgent


# ── LLM factory ───────────────────────────────────────────────────────────────

def _build_llm():
    """Build LLM. Groq primary, Gemini fallback."""
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    groq_key = os.getenv("GROQ_API_KEY", "")
    google_key = os.getenv("GOOGLE_API_KEY", os.getenv("GEMINI_API_KEY", ""))
    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    if provider == "groq" and groq_key and groq_key not in ("your_groq_key_here", ""):
        from langchain_groq import ChatGroq
        print(f"[AgenticOrchestrator] Provider: Groq / {groq_model}")
        return ChatGroq(model=groq_model, temperature=0, api_key=groq_key, max_retries=2), "groq"

    if google_key:
        from langchain_google_genai import ChatGoogleGenerativeAI
        print("[AgenticOrchestrator] Provider: Gemini 2.0 Flash")
        return ChatGoogleGenerativeAI(
            model="gemini-2.0-flash", temperature=0, google_api_key=google_key
        ), "gemini"

    raise RuntimeError("No LLM API key found. Set GOOGLE_API_KEY or GROQ_API_KEY in .env")


# ── Synthesize prompt ─────────────────────────────────────────────────────────

SYNTHESIZE_PROMPT = """You are a senior credit analyst AI agent. Review the assessment data below
and produce the FINAL credit decision with a professional report.

== BORROWER ==
Name: {borrower_name} | ID: {borrower_id} | Scenario: {scenario}

== SCORING RESULTS ==
Financial Score: {financial_score}/1000 | Underbanked: {is_underbanked}
Alternative Data Score: {alternative_score}/1000
Composite Score: {composite_score}/1000
Risk Tier: {risk_tier}
Initial Tool Decision: {initial_decision}
Credit Limit: ${credit_limit:,.0f} | Interest Rate: {interest_rate}
Confidence: {confidence}

== STRATEGY USED ==
{strategy_description}

== FAIRNESS CHECK ==
Bias Detected: {bias_detected} | Metrics: {fairness_json}

== KEY FACTORS ==
Strengths: {strengths_json}
Concerns: {concerns_json}
SHAP Features: {shap_json}

== YOUR TASK ==
1. Review all data and decide: APPROVE, ESCALATE, or DENY
2. OVERRIDE RULES (mandatory):
   - If bias_detected=true AND initial decision=APPROVE -> change to ESCALATE
   - If confidence < 0.70 AND initial decision=APPROVE -> change to ESCALATE
3. Write a 2-3 paragraph professional credit assessment report
4. Explain your reasoning

Respond with ONLY this JSON (no markdown):
{{"decision":"APPROVE","composite_score":{composite_score},"risk_tier":"{risk_tier}","financial_score":{financial_score},"alternative_score":{alternative_score},"is_underbanked":{is_underbanked_lower},"credit_limit":{credit_limit},"interest_rate_range":"{interest_rate}","confidence":{confidence},"bias_detected":{bias_detected_lower},"fairness_metrics":{fairness_json},"key_strengths":{strengths_json},"key_concerns":{concerns_json},"report":"Your report here","reasoning":"Your reasoning here","borrower_name":"{borrower_name}","scenario":"{scenario}","data_completeness":{data_completeness},"shap_summary":{shap_json},"score_breakdown":{score_breakdown_json},"alternative_signals":{alt_signals_json}}}"""


# ── Main class ────────────────────────────────────────────────────────────────

class AgenticOrchestratorAgent:
    """Smart-Execute Agentic AI orchestrator. 1 LLM call per assessment."""

    def __init__(self):
        self.llm, self.provider = _build_llm()
        self._data = DataCollectionAgent()
        self._financial = FinancialScoringAgent()
        self._alternative = AlternativeDataAgent()
        self._risk = RiskDecisionAgent()
        self._explain = ExplainabilityAgent()
        self._fairness = BiasFairnessAgent()
        print("[AgenticOrchestrator] Smart-Execute agent ready (1 LLM call/assessment).")

    def run(self, borrower_id: str) -> dict:
        """Run assessment for a pre-defined persona."""
        try:
            data = self._data.run(borrower_id)
        except (InsufficientDataError, ValueError) as e:
            return {"error": str(e), "borrower_id": borrower_id}
        return self._execute_pipeline(borrower_id, data)

    def run_custom(self, custom_data: dict) -> dict:
        """Run assessment for user-provided custom data."""
        try:
            data = self._data.run_custom(custom_data)
        except InsufficientDataError as e:
            return {"error": str(e), "borrower_id": "custom_user"}
        return self._execute_pipeline("custom_user", data)

    def _execute_pipeline(self, borrower_id: str, data: dict) -> dict:
        """Core pipeline: strategy → tools → LLM synthesize."""
        start = time.time()
        pipeline = []

        # ── Step 1: Data collected ────────────────────────────────────────────
        pipeline.append({
            "agent": "DataCollectionAgent", "status": "done",
            "output": f"Completeness: {data['data_completeness']:.0%} | Bank: {data['bank_data'] is not None}"
        })

        # ── Step 2: Smart Strategy (rule-based) ──────────────────────────────
        has_bank = data["bank_data"] is not None
        has_utility = data["utility_data"] is not None
        has_mobile = data["mobile_data"] is not None

        if not has_bank:
            strategy = "alternative_focus"
            strategy_desc = (
                "ALTERNATIVE FOCUS: No bank account (thin-file). "
                "Using utility + mobile data with 60% weight for financial inclusion."
            )
        elif has_utility or has_mobile:
            strategy = "hybrid"
            strategy_desc = (
                "HYBRID: Bank data + alternative data. "
                "XGBoost ML model + SHAP + alternative signals."
            )
        else:
            strategy = "standard"
            strategy_desc = "STANDARD: Traditional banking data with XGBoost + SHAP."

        pipeline.append({
            "agent": "StrategyPlanner", "status": "done",
            "output": f"Strategy: {strategy} | Bank: {has_bank} | Alt: {has_utility or has_mobile}",
        })

        # ── Step 3: Execute all scoring tools ─────────────────────────────────
        pipeline.append({"agent": "FinancialScoringAgent", "status": "running"})
        fin = self._financial.run(data["bank_data"])
        pipeline[-1]["status"] = "done"
        pipeline[-1]["output"] = f"Score: {fin['financial_score']} | Underbanked: {fin['is_underbanked']}"

        alt_result = {"alternative_score": 0, "signals": {}, "alternative_weight": 0.3}
        if has_utility or has_mobile:
            pipeline.append({"agent": "AlternativeDataAgent", "status": "running"})
            alt_result = self._alternative.run(
                data["utility_data"], data["mobile_data"], has_bank_data=has_bank
            )
            pipeline[-1]["status"] = "done"
            pipeline[-1]["output"] = f"Score: {alt_result['alternative_score']}"

        pipeline.append({"agent": "RiskDecisionAgent", "status": "running"})
        risk = self._risk.run(
            financial_score=fin["financial_score"],
            alternative_score=alt_result["alternative_score"],
            is_underbanked=fin["is_underbanked"],
        )
        pipeline[-1]["status"] = "done"
        pipeline[-1]["output"] = f"{risk['decision']} | Score: {risk['composite_score']} | {risk['risk_tier']}"

        pipeline.append({"agent": "ExplainabilityAgent", "status": "running"})
        explain = self._explain.run(
            borrower_name=data["name"], features=fin["features"],
            shap_summary=fin["shap_summary"], composite_score=risk["composite_score"],
            financial_score=fin["financial_score"],
            alternative_score=alt_result["alternative_score"],
            decision=risk["decision"], risk_tier=risk["risk_tier"],
            is_underbanked=fin["is_underbanked"],
        )
        pipeline[-1]["status"] = "done"
        pipeline[-1]["output"] = f"Report: {len(explain['report'])} chars"

        pipeline.append({"agent": "BiasFairnessAgent", "status": "running"})
        fairness = self._fairness.run(
            decision=risk["decision"],
            composite_score=risk["composite_score"],
            profile=data.get("profile", {}),
        )
        pipeline[-1]["status"] = "done"
        pipeline[-1]["output"] = f"Bias: {fairness['bias_detected']}"

        # ── Step 4: LLM SYNTHESIZE ────────────────────────────────────────────
        pipeline.append({"agent": "LLM-AgentSynthesizer", "status": "running"})
        prompt = SYNTHESIZE_PROMPT.format(
            borrower_name=data["name"], borrower_id=borrower_id,
            scenario=data["scenario"], strategy_description=strategy_desc,
            financial_score=fin["financial_score"],
            is_underbanked=fin["is_underbanked"],
            is_underbanked_lower=str(fin["is_underbanked"]).lower(),
            alternative_score=alt_result["alternative_score"],
            composite_score=risk["composite_score"],
            risk_tier=risk["risk_tier"],
            initial_decision=risk["decision"],
            credit_limit=risk["credit_limit"],
            interest_rate=risk["interest_rate_range"],
            confidence=risk["confidence"],
            bias_detected=fairness["bias_detected"],
            bias_detected_lower=str(fairness["bias_detected"]).lower(),
            fairness_json=json.dumps(fairness["fairness_metrics"]),
            strengths_json=json.dumps(explain["key_strengths"]),
            concerns_json=json.dumps(explain["key_concerns"]),
            shap_json=json.dumps(fin["shap_summary"]),
            data_completeness=data["data_completeness"],
            score_breakdown_json=json.dumps(risk.get("score_breakdown", {})),
            alt_signals_json=json.dumps(alt_result.get("signals", {})),
        )
        final = self._llm_call(prompt)
        pipeline[-1]["status"] = "done"
        pipeline[-1]["output"] = f"Decision: {final.get('decision', '?')}"

        # ── Fill defaults from tool results ───────────────────────────────────
        defaults = {
            "decision": risk["decision"],
            "composite_score": risk["composite_score"],
            "risk_tier": risk["risk_tier"],
            "financial_score": fin["financial_score"],
            "alternative_score": alt_result["alternative_score"],
            "is_underbanked": fin["is_underbanked"],
            "credit_limit": risk["credit_limit"],
            "interest_rate_range": risk["interest_rate_range"],
            "confidence": risk["confidence"],
            "bias_detected": fairness["bias_detected"],
            "fairness_metrics": fairness["fairness_metrics"],
            "key_strengths": explain["key_strengths"],
            "key_concerns": explain["key_concerns"],
            "report": explain["report"],
            "report_id": explain.get("report_id"),
            "generated_at": explain.get("generated_at"),
            "next_steps": explain.get("next_steps", []),
            "reasoning": strategy_desc,
            "borrower_name": data["name"],
            "scenario": data["scenario"],
            "data_completeness": data["data_completeness"],
            "shap_summary": fin["shap_summary"],
            "score_breakdown": risk.get("score_breakdown", {}),
            "alternative_signals": alt_result.get("signals", {}),
            "anomalies": data.get("anomalies", []),
        }
        for k, v in defaults.items():
            final.setdefault(k, v)

        final.update({
            "borrower_id": borrower_id,
            "agent_pipeline": pipeline,
            "processing_time_ms": int((time.time() - start) * 1000),
            "agentic_iterations": 1,
            "agentic_mode": True,
            "strategy": strategy,
        })
        return final

    def _llm_call(self, prompt: str, max_retries: int = 3, base_wait: int = 15) -> dict:
        """Single LLM call -> parsed JSON. Retries on rate limit."""
        from langchain_core.messages import HumanMessage

        for attempt in range(max_retries + 1):
            try:
                resp = self.llm.invoke([HumanMessage(content=prompt)])
                text = resp.content.strip()
                if "```json" in text:
                    text = text.split("```json", 1)[1].split("```", 1)[0].strip()
                elif "```" in text:
                    text = text.split("```", 1)[1].split("```", 1)[0].strip()
                return json.loads(text)
            except json.JSONDecodeError:
                print(f"[AgenticOrchestrator] JSON parse error. Raw: {text[:200]}")
                return {}
            except Exception as e:
                err = str(e).lower()
                is_limit = any(k in err for k in [
                    "429", "rate_limit", "ratelimit", "quota",
                    "resourceexhausted", "too many requests",
                ])
                if is_limit and attempt < max_retries:
                    wait = base_wait * (2 ** attempt)
                    print(f"[AgenticOrchestrator] Rate limit ({self.provider}). "
                          f"Retry {attempt+1}/{max_retries} in {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"[AgenticOrchestrator] LLM error: {e}")
                    return {}
        return {}
