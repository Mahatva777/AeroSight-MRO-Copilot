#!/usr/bin/env python3
"""
trust_check.py — Rule-Based Maintenance Record Trust Scoring (V1)

NOTE: This is a rule-based V1 implementation. An ML-based anomaly
classifier (e.g. Isolation Forest on historical maintenance patterns)
is a planned future enhancement for V2.

Checks maintenance records against aviation documentation standards
and produces a trust score (0–100) with a list of flagged issues.
"""

import json
import os
from datetime import datetime, timedelta

# ── paths ────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAINTENANCE_LOGS_PATH = os.path.join(ROOT, "data", "maintenance_logs.json")

# ── rule configuration ───────────────────────────────────────────────────────
# Starting trust score
BASE_TRUST_SCORE = 100

# Penalty definitions (tuned so demo unit ≈ 40–45)
PENALTY_MISSING_SERIAL = 25       # per part with null/empty serial number
PENALTY_INSPECTION_GAP = 15       # triggered if last inspection > threshold
PENALTY_MISSING_SIGNOFF = 20      # no inspector sign-off on record

# Thresholds
INSPECTION_GAP_DAYS = 180         # 6 months without inspection = flagged

# Reference date for gap calculations (in production: datetime.now())
REFERENCE_DATE = datetime(2026, 7, 5)

# ── lazy-loaded data ─────────────────────────────────────────────────────────
_maintenance_logs: list[dict] | None = None


def _load_logs() -> list[dict]:
    """Load maintenance logs from JSON (once)."""
    global _maintenance_logs
    if _maintenance_logs is None:
        with open(MAINTENANCE_LOGS_PATH, "r") as f:
            _maintenance_logs = json.load(f)
    return _maintenance_logs


def _get_record(unit_id: int) -> dict:
    """Look up a single unit's maintenance record."""
    logs = _load_logs()
    for record in logs:
        if record["unit_id"] == unit_id:
            return record
    raise ValueError(
        f"No maintenance record found for unit {unit_id}. "
        f"Available units: {[r['unit_id'] for r in logs]}"
    )


def check_record_trust(unit_id: int) -> dict:
    """
    Run rule-based trust checks on a unit's maintenance record.

    Rules applied:
      (a) Missing part lineage — null or empty part_serial_number
      (b) Inspection date gap — last_inspection_date > threshold days ago
      (c) Missing sign-off — signed_off_by is null or empty

    Each triggered rule deducts a defined penalty from the base
    trust_score of 100.

    Parameters
    ----------
    unit_id : int
        Engine unit identifier.

    Returns
    -------
    dict
        {
            "unit_id": int,
            "trust_score": int,
            "issues": [str, ...],
            "checks_passed": int,
            "checks_failed": int,
        }
    """
    record = _get_record(unit_id)
    score = BASE_TRUST_SCORE
    issues = []
    checks_passed = 0
    total_checks = 0

    # ── Rule (a): Missing part lineage / serial number ───────────────────
    replaced_parts = record.get("replaced_parts", [])
    for part in replaced_parts:
        total_checks += 1
        serial = part.get("part_serial_number")
        part_name = part.get("part_name", "Unknown Part")
        if serial is None or (isinstance(serial, str) and serial.strip() == ""):
            score -= PENALTY_MISSING_SERIAL
            issues.append(
                f"MISSING PART LINEAGE: '{part_name}' has missing part lineage "
                f"documentation — no serial number recorded "
                f"(technician: {part.get('technician_id', 'N/A')}, "
                f"install date: {part.get('install_date', 'N/A')})"
            )
        else:
            checks_passed += 1

    # ── Rule (b): Inspection date gap ────────────────────────────────────
    total_checks += 1
    last_inspection = record.get("last_inspection_date")
    if last_inspection:
        try:
            insp_date = datetime.strptime(last_inspection, "%Y-%m-%d")
            gap_days = (REFERENCE_DATE - insp_date).days
            if gap_days > INSPECTION_GAP_DAYS:
                score -= PENALTY_INSPECTION_GAP
                issues.append(
                    f"INSPECTION OVERDUE: Last inspection was {gap_days} days ago "
                    f"({last_inspection}), exceeding the {INSPECTION_GAP_DAYS}-day "
                    f"threshold — component '{record.get('component_name', 'N/A')}' "
                    f"requires re-inspection"
                )
            else:
                checks_passed += 1
        except ValueError:
            score -= PENALTY_INSPECTION_GAP
            issues.append(
                f"INVALID INSPECTION DATE: Cannot parse '{last_inspection}' — "
                f"treat as missing inspection"
            )
    else:
        score -= PENALTY_INSPECTION_GAP
        issues.append(
            "MISSING INSPECTION DATE: No last_inspection_date recorded"
        )

    # ── Rule (c): Missing sign-off ───────────────────────────────────────
    total_checks += 1
    signed_off = record.get("signed_off_by")
    if signed_off is None or (isinstance(signed_off, str) and signed_off.strip() == ""):
        score -= PENALTY_MISSING_SIGNOFF
        issues.append(
            f"MISSING SIGN-OFF: Maintenance record for "
            f"'{record.get('component_name', 'N/A')}' has no inspector sign-off — "
            f"work cannot be verified as airworthy"
        )
    else:
        checks_passed += 1

    # Clamp score to [0, 100]
    score = max(0, min(100, score))

    return {
        "unit_id": unit_id,
        "trust_score": score,
        "issues": issues,
        "checks_passed": checks_passed,
        "checks_failed": total_checks - checks_passed,
    }


# ── smoke test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Test on the demo unit (42)
    result = check_record_trust(42)
    print(f"check_record_trust(42) →")
    print(json.dumps(result, indent=2))

    print("\n" + "─" * 50)

    # Quick check: run on a clean unit for comparison
    result_clean = check_record_trust(18)
    print(f"\ncheck_record_trust(18) → trust_score={result_clean['trust_score']}")
