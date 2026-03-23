"""
data_collection.py
DataCollectionAgent — fetch mock borrower data from personas.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mock_data.personas import PERSONAS


class InsufficientDataError(Exception):
    pass


class DataCollectionAgent:
    """Fetch and validate borrower data from mock data store."""

    def run(self, borrower_id: str) -> dict:
        """
        Parameters
        ----------
        borrower_id : str — e.g. "borrower_001"

        Returns
        -------
        dict with keys: raw_data, data_completeness, sources_available, anomalies
        """
        if borrower_id not in PERSONAS:
            raise ValueError(f"Unknown borrower_id: {borrower_id}")

        persona = PERSONAS[borrower_id]
        return self._build_result(borrower_id, persona)

    def run_custom(self, custom_data: dict) -> dict:
        """
        Accept user-provided data directly (no persona lookup).

        Parameters
        ----------
        custom_data : dict with keys: name, scenario, bank_data, utility_data,
                      mobile_data, profile

        Returns
        -------
        dict — same format as run()
        """
        return self._build_result("custom_user", custom_data)

    def _validate_schema(self, persona: dict) -> list:
        """
        Validate schema and flag anomalies.

        Checks:
        - Negative income values
        - Implausible mobile_data monthly_volume (< 0 or > 10B VND)
        - Required field types

        Returns
        -------
        list of anomaly descriptions
        """
        anomalies = []

        # Validate bank_data
        bank_data = persona.get("bank_data")
        if bank_data is not None:
            # Check for negative income
            monthly_income = bank_data.get("monthly_income", 0)
            if monthly_income < 0:
                anomalies.append(f"Negative monthly_income: {monthly_income}")

            annual_inc = bank_data.get("annual_inc", 0)
            if annual_inc < 0:
                anomalies.append(f"Negative annual_inc: {annual_inc}")

            # Check DTI range (should be 0-1 or 0-100%)
            dti = bank_data.get("dti", 0)
            if dti < 0:
                anomalies.append(f"Negative DTI: {dti}")
            elif dti > 1 and dti <= 100:
                pass  # Valid percentage format
            elif dti > 100:
                anomalies.append(f"Implausible DTI: {dti}")

            # Check loan amount
            loan_amnt = bank_data.get("loan_amnt", 0)
            if loan_amnt < 0:
                anomalies.append(f"Negative loan_amnt: {loan_amnt}")

            # Check on_time_rate range (0-1)
            on_time_rate = bank_data.get("on_time_rate", 0)
            if on_time_rate < 0 or on_time_rate > 1:
                anomalies.append(f"Invalid on_time_rate (should be 0-1): {on_time_rate}")

            # Check revol_util range
            revol_util = bank_data.get("revol_util", 0)
            if revol_util < 0:
                anomalies.append(f"Negative revol_util: {revol_util}")

        # Validate mobile_data
        mobile_data = persona.get("mobile_data")
        if mobile_data is not None:
            monthly_volume = mobile_data.get("monthly_volume", 0)
            if monthly_volume < 0:
                anomalies.append(f"Negative mobile monthly_volume: {monthly_volume}")
            elif monthly_volume > 10_000_000_000:  # 10 billion VND
                anomalies.append(f"Implausible mobile monthly_volume (> 10B VND): {monthly_volume}")

            consistency_score = mobile_data.get("consistency_score", 0)
            if consistency_score < 0 or consistency_score > 1:
                anomalies.append(f"Invalid consistency_score (should be 0-1): {consistency_score}")

        # Validate utility_data
        utility_data = persona.get("utility_data")
        if utility_data is not None:
            on_time_rate = utility_data.get("on_time_rate", 0)
            if on_time_rate < 0 or on_time_rate > 1:
                anomalies.append(f"Invalid utility on_time_rate (should be 0-1): {on_time_rate}")

            months_history = utility_data.get("months_history", 0)
            if months_history < 0:
                anomalies.append(f"Negative months_history: {months_history}")

        return anomalies

    def _build_result(self, borrower_id: str, persona: dict) -> dict:
        """Shared logic for both run() and run_custom()."""
        sources = {
            "bank_data": persona.get("bank_data") is not None,
            "utility_data": persona.get("utility_data") is not None,
            "mobile_data": persona.get("mobile_data") is not None,
        }
        available = sum(sources.values())
        data_completeness = available / 3.0

        if data_completeness < 0.33:
            raise InsufficientDataError(
                f"Borrower {borrower_id} has insufficient data "
                f"(completeness={data_completeness:.0%}). "
                "At least 1 data source required."
            )

        # Validate schema and collect anomalies
        anomalies = self._validate_schema(persona)

        return {
            "borrower_id": borrower_id,
            "name": persona.get("name", "Custom User"),
            "scenario": persona.get("scenario", "Custom input assessment"),
            "bank_data": persona.get("bank_data"),
            "utility_data": persona.get("utility_data"),
            "mobile_data": persona.get("mobile_data"),
            "profile": persona.get("profile", {}),
            "data_completeness": data_completeness,
            "sources_available": sources,
            "anomalies": anomalies,
        }
