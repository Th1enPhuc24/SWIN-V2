"""
report_generator.py
Call Anthropic Claude API to generate a human-readable credit assessment report.
Falls back gracefully if API key is not set.
"""

import os
import uuid
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List

try:
    import anthropic
    _CLIENT_AVAILABLE = True
except ImportError:
    _CLIENT_AVAILABLE = False


def _get_client() -> Optional[object]:
    if not _CLIENT_AVAILABLE:
        return None
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key or api_key == "your_key_here":
        return None
    return anthropic.Anthropic(api_key=api_key)


def _generate_next_steps(decision: str, is_underbanked: bool, key_concerns: list) -> List[str]:
    """
    Generate actionable recommendations based on decision type.
    """
    next_steps = []

    if decision == "APPROVE":
        next_steps.append("Proceed with loan disbursement after final document verification")
        next_steps.append("Set up automatic payment reminders for the borrower")
        if is_underbanked:
            next_steps.append("Consider offering a credit-building program to establish traditional credit history")
            next_steps.append("Schedule 3-month follow-up review to monitor payment behavior")
        else:
            next_steps.append("Offer credit line increase consideration after 6 months of on-time payments")

    elif decision == "ESCALATE":
        next_steps.append("Assign to senior credit analyst for manual review within 48 hours")
        next_steps.append("Request additional documentation to clarify risk factors")
        if is_underbanked:
            next_steps.append("Consider requesting 3 months of bank statements or alternative income verification")
        if any("delinquenc" in c.lower() for c in key_concerns):
            next_steps.append("Request explanation letter for past delinquencies")
        if any("utilization" in c.lower() or "dti" in c.lower() for c in key_concerns):
            next_steps.append("Consider reduced loan amount with lower credit limit")
        next_steps.append("Evaluate collateral or co-signer options to mitigate risk")

    elif decision == "DENY":
        next_steps.append("Send formal denial letter with specific reasons as required by regulations")
        next_steps.append("Provide information about credit counseling resources")
        next_steps.append("Advise reapplication timeline (typically 6-12 months after addressing concerns)")
        if any("delinquenc" in c.lower() for c in key_concerns):
            next_steps.append("Recommend settling outstanding delinquencies before reapplication")
        if is_underbanked:
            next_steps.append("Suggest opening a basic savings account to build banking history")
        next_steps.append("Offer alternative products if available (e.g., secured credit card, smaller loan)")

    return next_steps[:5]  # Limit to 5 recommendations


def generate_report(
    borrower_name: str,
    composite_score: int,
    risk_tier: str,
    decision: str,
    financial_score: int,
    alternative_score: int,
    key_strengths: list,
    key_concerns: list,
    is_underbanked: bool,
    shap_summary: dict,
) -> Dict[str, Any]:
    """
    Generate structured credit assessment report with metadata.

    Returns
    -------
    dict containing:
        - report_id: UUID4 string
        - generated_at: ISO8601 timestamp
        - summary: Executive summary text
        - sections: dict with score_breakdown, key_strengths, key_concerns,
                    decision_rationale, next_steps
        - report: Full report text (for backward compatibility)
    """
    report_id = str(uuid.uuid4())
    generated_at = datetime.now(timezone.utc).isoformat()

    api_key = os.getenv("ANTHROPIC_API_KEY", "")

    strengths_text = "\n".join(f"- {s}" for s in key_strengths)
    concerns_text = "\n".join(f"- {c}" for c in key_concerns)

    system_prompt = "You are a senior credit analyst at a fintech company. Generate clear, professional credit assessment reports that are easy for loan officers to understand."
    user_prompt = f"""Generate a professional credit assessment report for:

Borrower: {borrower_name}
Composite Credit Score: {composite_score}/1000
Risk Tier: {risk_tier}
Decision: {decision}
Financial Score: {financial_score}/1000
Alternative Data Score: {alternative_score}/1000
Thin-file Applicant: {"Yes" if is_underbanked else "No"}

Key Strengths:
{strengths_text}

Key Concerns:
{concerns_text}

Top SHAP Feature Contributions (positive = risk increasing):
{_format_shap(shap_summary)}

Write a clear 3-paragraph report:
1. Executive Summary (decision + score rationale)
2. Strengths and positive indicators
3. Risk factors and recommendations

Keep language professional but accessible. Max 300 words."""

    report_text = None
    try:
        if api_key.startswith("AIza"):
            # Use Google Gemini API
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel("gemini-2.5-flash", system_instruction=system_prompt)
            response = model.generate_content(user_prompt)
            report_text = response.text
        elif api_key.startswith("sk-ant"):
            # Use Anthropic Claude API
            client = _get_client()
            if client is not None:
                message = client.messages.create(
                    model="claude-3-5-sonnet-20240620",
                    max_tokens=600,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                report_text = message.content[0].text
    except Exception as e:
        print(f"[report_generator] LLM API error: {e}. Using fallback.")

    # ── Fallback template ────────────────────────────────────────────────────
    if report_text is None:
        decision_text = {
            "APPROVE": "approved for credit",
            "ESCALATE": "flagged for manual review",
            "DENY": "declined at this time",
        }.get(decision, decision)

        thin_note = (
            "\n\nNotably, this applicant lacks traditional banking history. "
            "The assessment relied heavily on alternative data sources including "
            "utility payment history and mobile money transaction patterns, "
            "which demonstrated strong financial discipline." if is_underbanked else ""
        )

        report_text = f"""CREDIT ASSESSMENT REPORT — {borrower_name}

EXECUTIVE SUMMARY
{borrower_name} has been {decision_text} with a composite credit score of {composite_score}/1000, placing them in the {risk_tier} category. The assessment combines financial scoring ({financial_score}/1000) with alternative data analysis ({alternative_score}/1000).{thin_note}

STRENGTHS
{strengths_text}

RISK FACTORS & RECOMMENDATIONS
{concerns_text}

This assessment was generated by the CreditAgent AI system and should be reviewed by a qualified credit officer before final disbursement decisions."""

    # Generate next steps
    next_steps = _generate_next_steps(decision, is_underbanked, key_concerns)

    # Decision rationale
    decision_rationale = _generate_decision_rationale(
        decision, composite_score, risk_tier, is_underbanked, key_strengths, key_concerns
    )

    return {
        "report_id": report_id,
        "generated_at": generated_at,
        "summary": f"{borrower_name}: {decision} (Score: {composite_score}/1000, {risk_tier})",
        "sections": {
            "score_breakdown": {
                "composite_score": composite_score,
                "financial_score": financial_score,
                "alternative_score": alternative_score,
                "risk_tier": risk_tier,
            },
            "key_strengths": key_strengths,
            "key_concerns": key_concerns,
            "decision_rationale": decision_rationale,
            "next_steps": next_steps,
        },
        "next_steps": next_steps,
        "report": report_text,
    }


def _generate_decision_rationale(
    decision: str,
    composite_score: int,
    risk_tier: str,
    is_underbanked: bool,
    key_strengths: list,
    key_concerns: list,
) -> str:
    """Generate explanation for why this decision was made."""
    if decision == "APPROVE":
        rationale = (
            f"The borrower achieved a composite score of {composite_score}/1000, "
            f"placing them in the {risk_tier} category. "
        )
        if key_strengths:
            rationale += f"Key positive factors include: {key_strengths[0].split(':')[0] if ':' in key_strengths[0] else key_strengths[0]}. "
        if is_underbanked:
            rationale += "Despite limited traditional banking history, strong alternative data signals support approval."
        else:
            rationale += "The overall credit profile meets lending criteria for approval."

    elif decision == "ESCALATE":
        rationale = (
            f"The composite score of {composite_score}/1000 ({risk_tier}) falls within "
            "the borderline range requiring senior analyst review. "
        )
        if key_concerns:
            rationale += f"Primary concerns: {key_concerns[0].split(':')[0] if ':' in key_concerns[0] else key_concerns[0]}. "
        rationale += "Manual review recommended to evaluate mitigating factors."

    else:  # DENY
        rationale = (
            f"The composite score of {composite_score}/1000 ({risk_tier}) indicates "
            "elevated credit risk beyond acceptable thresholds. "
        )
        if key_concerns:
            rationale += f"Critical risk factors: {key_concerns[0].split(':')[0] if ':' in key_concerns[0] else key_concerns[0]}."

    return rationale


def _format_shap(shap_summary: dict) -> str:
    if not shap_summary:
        return "N/A"
    lines = []
    for feat, val in sorted(shap_summary.items(), key=lambda x: abs(x[1]), reverse=True)[:5]:
        direction = "↑ risk" if val > 0 else "↓ risk"
        lines.append(f"  {feat}: {val:+.3f} ({direction})")
    return "\n".join(lines)
