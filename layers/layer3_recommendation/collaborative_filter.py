import sqlite3
from typing import Optional

from config.agent_config import COLD_START_THRESHOLD
from layers.layer3_recommendation.treatment_catalogue import (
    get_cold_start_treatments,
)


def count_actioned_outcomes(db_conn: sqlite3.Connection) -> int:
    row = db_conn.execute(
        "SELECT COUNT(*) AS n FROM recommendations WHERE actioned = 1 AND outcome IS NOT NULL"
    ).fetchone()
    return row['n'] if row else 0


def is_cold_start(db_conn: sqlite3.Connection) -> bool:
    return count_actioned_outcomes(db_conn) < COLD_START_THRESHOLD


def recommend_treatment(
    account_id: str,
    propensity_score: float,
    risk_tier: str,
    latest_intel: Optional[dict],
    db_conn: sqlite3.Connection,
) -> tuple[list[dict], str]:
    """
    Returns (ranked_treatments, selection_mode).

    selection_mode is 'COLD' or 'WARM' — stored on each recommendation row
    so we can track when the system transitions and compare outcome quality.
    """
    commitment_type = (latest_intel or {}).get('commitment_type', 'DEFLECTION')

    if is_cold_start(db_conn):
        treatments = get_cold_start_treatments(risk_tier, commitment_type)
        ranked = [
            {'action_type': t, 'score': round(1.0 - (i * 0.1), 2)}
            for i, t in enumerate(treatments)
        ]
        return ranked, 'COLD'

    return _cf_recommend(account_id, propensity_score, risk_tier, latest_intel, db_conn)


def _cf_recommend(
    account_id: str,
    propensity_score: float,
    risk_tier: str,
    latest_intel: Optional[dict],
    db_conn: sqlite3.Connection,
) -> tuple[list[dict], str]:
    """
    Collaborative filtering: find similar accounts, score treatments by their outcomes.
    Falls back to cold-start matrix if no similar accounts found.
    """
    commitment_type = (latest_intel or {}).get('commitment_type', 'DEFLECTION')

    score_band_low = max(0.0, propensity_score - 0.15)
    score_band_high = min(1.0, propensity_score + 0.15)

    similar_rows = db_conn.execute("""
        SELECT r.account_id, r.action_type,
               CASE r.outcome
                   WHEN 'FULL_PAYMENT'    THEN 1.0
                   WHEN 'PROMISE_KEPT'    THEN 0.7
                   WHEN 'PARTIAL_PAYMENT' THEN 0.5
                   WHEN 'PROMISE_BROKEN'  THEN 0.1
                   ELSE 0.0
               END AS outcome_score
        FROM recommendations r
        JOIN predictions p ON r.prediction_id = p.prediction_id
        WHERE r.actioned = 1
          AND r.outcome IS NOT NULL
          AND p.risk_tier = ?
          AND p.propensity_score BETWEEN ? AND ?
          AND r.account_id != ?
        ORDER BY r.recommended_at DESC
        LIMIT 200
    """, (risk_tier, score_band_low, score_band_high, account_id)).fetchall()

    if not similar_rows:
        cold = get_cold_start_treatments(risk_tier, commitment_type)
        ranked = [{'action_type': t, 'score': round(1.0 - (i * 0.1), 2)} for i, t in enumerate(cold)]
        return ranked, 'WARM'

    treatment_scores: dict[str, list[float]] = {}
    for row in similar_rows:
        treatment_scores.setdefault(row['action_type'], []).append(row['outcome_score'])

    averaged = {
        t: round(sum(scores) / len(scores), 3)
        for t, scores in treatment_scores.items()
    }

    ranked = sorted(
        [{'action_type': t, 'score': s} for t, s in averaged.items()],
        key=lambda x: x['score'],
        reverse=True,
    )

    existing_types = {r['action_type'] for r in ranked}
    for fallback in get_cold_start_treatments(risk_tier, commitment_type):
        if len(ranked) >= 3:
            break
        if fallback not in existing_types:
            ranked.append({'action_type': fallback, 'score': 0.3})

    return ranked[:3], 'WARM'
