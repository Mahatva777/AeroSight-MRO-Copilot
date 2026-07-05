#!/usr/bin/env python3
"""
decision_engine.py — Explainable Recommendation Engine for AeroSight MRO Copilot.

Combines outputs from predict.py (RUL), trust_check.py (record trust),
and retrieval.py (manual RAG) into a single recommendation with a
full audit trail for regulatory transparency.
"""

import json
import os
import sys
from datetime import datetime

# Ensure src/ is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predict import predict_rul
from trust_check import check_record_trust
from retrieval import retrieve_relevant_section


def get_recommendation(unit_id: int) -> dict:
    """
    Produce an explainable maintenance recommendation for a given unit.

    Calls all three sub-modules (RUL prediction, trust scoring, manual
    retrieval), applies the decision rules, and returns a complete
    audit trail.

    Decision Rules
    --------------
    1. predicted_rul < 25 AND trust_score < 60
       → "Hold release, request supervisor verification"
    2. predicted_rul < 25 AND trust_score >= 60
       → "Schedule immediate inspection"
    3. predicted_rul < 75
       → "Schedule maintenance"
    4. else
       → "Continue operation"

    Parameters
    ----------
    unit_id : int
        Engine unit identifier.

    Returns
    -------
    dict
        Full audit trail with every value used in the decision.
    """
    # ── 1. Call sub-modules ───────────────────────────────────────────────
    rul_result = predict_rul(unit_id)
    trust_result = check_record_trust(unit_id)

    predicted_rul = rul_result["predicted_rul"]
    engine_health_status = rul_result["engine_health_status"]
    trust_score = trust_result["trust_score"]
    issues = trust_result["issues"]

    # ── 2. Retrieve relevant manual section for the primary issue ────────
    if issues:
        primary_issue = issues[0]  # most critical issue first
        retrieval_result = retrieve_relevant_section(primary_issue)
    else:
        primary_issue = None
        retrieval_result = {
            "section_title": "N/A",
            "section_text": "No issues detected — no manual lookup required.",
            "similarity_score": 0.0,
        }

    # ── 3. Apply decision rules ──────────────────────────────────────────
    if predicted_rul < 25 and trust_score < 60:
        rule_fired = "Rule 1: RUL < 25 AND trust_score < 60"
        recommendation = "Hold release, request supervisor verification"
    elif predicted_rul < 25 and trust_score >= 60:
        rule_fired = "Rule 2: RUL < 25 AND trust_score >= 60"
        recommendation = "Schedule immediate inspection"
    elif predicted_rul < 75:
        rule_fired = "Rule 3: RUL < 75"
        recommendation = "Schedule maintenance"
    else:
        rule_fired = "Rule 4: RUL >= 75 (nominal)"
        recommendation = "Continue operation"

    # ── 4. Build audit trail ─────────────────────────────────────────────
    audit_trail = {
        "timestamp": datetime.now().isoformat(),
        "unit_id": unit_id,
        "predicted_rul": predicted_rul,
        "engine_health_status": engine_health_status,
        "trust_score": trust_score,
        "issues": issues,
        "checks_passed": trust_result["checks_passed"],
        "checks_failed": trust_result["checks_failed"],
        "primary_issue": primary_issue,
        "retrieved_section_title": retrieval_result["section_title"],
        "retrieved_section_text": retrieval_result["section_text"],
        "retrieval_similarity_score": retrieval_result["similarity_score"],
        "rule_fired": rule_fired,
        "recommendation": recommendation,
    }

    return audit_trail


# ── smoke test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = get_recommendation(42)
    print("get_recommendation(42) →")
    print(json.dumps(result, indent=2))
