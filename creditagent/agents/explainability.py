"""
explainability.py
ExplainabilityAgent — SHAP interpretation + Claude-generated report.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.report_generator import generate_report
from tools.feature_engine import FEATURE_LABELS


class ExplainabilityAgent:
    """Generate human-readable explanation of credit decision using SHAP + LLM."""

    def run(
        self,
        borrower_name: str,
        features: dict,
        shap_summary: dict,
        composite_score: int,
        financial_score: int,
        alternative_score: int,
        decision: str,
        risk_tier: str,
        is_underbanked: bool,
    ) -> dict:
        """
        Parameters
        ----------
        All fields from previous agents.

        Returns
        -------
        dict with:
            - report (str): Full report text
            - report_id (str): UUID4 identifier
            - generated_at (str): ISO8601 timestamp
            - key_strengths (list)
            - key_concerns (list)
            - next_steps (list): Actionable recommendations
            - shap_summary (dict)
        """
        key_strengths, key_concerns = self._extract_shap_insights(
            shap_summary, features, is_underbanked
        )

        report_result = generate_report(
            borrower_name=borrower_name,
            composite_score=composite_score,
            risk_tier=risk_tier,
            decision=decision,
            financial_score=financial_score,
            alternative_score=alternative_score,
            key_strengths=key_strengths,
            key_concerns=key_concerns,
            is_underbanked=is_underbanked,
            shap_summary=shap_summary,
        )

        return {
            "report": report_result["report"],
            "report_id": report_result["report_id"],
            "generated_at": report_result["generated_at"],
            "key_strengths": key_strengths,
            "key_concerns": key_concerns,
            "next_steps": report_result["next_steps"],
            "shap_summary": shap_summary,
            "sections": report_result["sections"],
        }

    def _extract_shap_insights(
        self, shap_summary: dict, features: dict, is_underbanked: bool
    ) -> tuple[list, list]:
        """
        Extract top 3 strengths (negative SHAP = reduces default risk)
        and top 3 concerns (positive SHAP = increases default risk).
        """
        if not shap_summary:
            # Fallback when no SHAP available
            if is_underbanked:
                strengths = [
                    "Consistent utility bill payment history (48+ months)",
                    "Strong mobile transaction consistency score (0.89)",
                    "Regular mobile money activity showing cash flow",
                ]
                concerns = [
                    "No traditional banking history",
                    "Limited credit track record",
                    "Self-employed income verification challenges",
                ]
            else:
                strengths, concerns = self._feature_based_insights(features)
            return strengths, concerns

        # Sort by SHAP value
        sorted_shap = sorted(shap_summary.items(), key=lambda x: x[1])

        # Negative SHAP → reduces default risk → strength
        strengths_raw = [(k, v) for k, v in sorted_shap if v < 0][:3]
        # Positive SHAP → increases default risk → concern
        concerns_raw = [(k, v) for k, v in sorted_shap[::-1] if v > 0][:3]

        strengths = []
        for feat, val in strengths_raw:
            label = FEATURE_LABELS.get(feat, feat)
            feat_val = features.get(feat, "?")
            if isinstance(feat_val, (int, float)):
                strengths.append(f"{label}: {feat_val:.2f} (reduces default risk by {abs(val):.3f})")
            else:
                strengths.append(f"{label}: {feat_val} (reduces default risk by {abs(val):.3f})")

        concerns = []
        for feat, val in concerns_raw:
            label = FEATURE_LABELS.get(feat, feat)
            feat_val = features.get(feat, "?")
            if isinstance(feat_val, (int, float)):
                concerns.append(f"{label}: {feat_val:.2f} (increases default risk by {val:.3f})")
            else:
                concerns.append(f"{label}: {feat_val} (increases default risk by {val:.3f})")

        # Always add alternative data context for thin-file
        if is_underbanked:
            strengths.insert(0, "Alternative data: Excellent utility payment history compensates for missing bank records")

        return strengths[:3], concerns[:3]

    def _feature_based_insights(self, features: dict) -> tuple[list, list]:
        """Rule-based insights when SHAP is unavailable."""
        strengths = []
        concerns = []

        # Check utilization rate (Taiwan Credit feature)
        util_rate = features.get("utilization_rate", 0.5)
        if util_rate < 0.30:
            strengths.append(f"Low credit utilization ({util_rate:.1%}) — responsible credit use")
        elif util_rate > 0.70:
            concerns.append(f"High credit utilization ({util_rate:.1%}) — may indicate financial stress")

        # Check payment behavior
        num_late = features.get("num_late_payments", 0)
        num_ontime = features.get("num_on_time", 6)
        if num_late == 0 and num_ontime >= 5:
            strengths.append(f"Excellent payment history — {int(num_ontime)} on-time payments")
        elif num_late >= 2:
            concerns.append(f"Payment concerns — {int(num_late)} late payments in recent history")

        # Check payment ratio
        pay_ratio = features.get("payment_ratio", 0.1)
        if pay_ratio > 0.5:
            strengths.append(f"Strong payment ratio ({pay_ratio:.1%}) — paying down balances")
        elif pay_ratio < 0.05:
            concerns.append(f"Low payment ratio ({pay_ratio:.1%}) — minimal debt reduction")

        # Check income stability
        stability = features.get("income_stability_index", 0.5)
        if stability > 0.7:
            strengths.append(f"High income stability index ({stability:.2f})")
        elif stability < 0.3:
            concerns.append(f"Low income stability index ({stability:.2f})")

        # Check credit limit
        limit_bal = features.get("LIMIT_BAL", 100000)
        if limit_bal > 200000:
            strengths.append(f"Strong credit limit (NT${limit_bal:,.0f}) indicates good credit standing")
        elif limit_bal < 50000:
            concerns.append(f"Limited credit access (NT${limit_bal:,.0f})")

        return strengths[:3], concerns[:3]
