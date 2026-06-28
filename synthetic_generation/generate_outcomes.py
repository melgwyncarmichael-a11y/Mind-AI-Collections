"""
Simulate 30-day payment outcomes for actioned recommendations.

Two modes:
  seed   — bulk-generate synthetic outcomes for existing recommendations
            so the system can transition from COLD to WARM CF mode.
            Run once after bootstrap to populate 100+ actioned outcomes.
  update — mark outcomes for recommendations actioned N days ago
            (run as part of a scheduled job, e.g. daily at T+30).

Usage:
    cd ~/mind_ai_collections
    python -m synthetic_generation.generate_outcomes --mode seed
    python -m synthetic_generation.generate_outcomes --mode update --days-ago 30
"""

import argparse
import random
import uuid
from datetime import date, timedelta

from config.db_config import get_connection, init_database
from synthetic_generation.generate_accounts import OUTCOME_WEIGHTS


def _simulate_outcome(tier: str, commitment_type: str | None, propensity_score: float) -> str:
    """
    Draw a payment outcome using tier base rates, adjusted for commitment signal.

    Commitment type modifies the base tier probabilities:
      HARD_PROMISE  → +20pp FULL_PAYMENT
      SOFT_INTENT   → +10pp FULL_PAYMENT
      HARDSHIP      → +15pp PARTIAL_PAYMENT (can't pay in full)
      DISPUTE       → -15pp FULL_PAYMENT (dispute delays payment)
      DEFLECTION    → -10pp FULL_PAYMENT
      AVOIDANCE     → -20pp FULL_PAYMENT
    """
    weights = dict(OUTCOME_WEIGHTS.get(tier, OUTCOME_WEIGHTS['MEDIUM']))

    adjustments = {
        'HARD_PROMISE':  {'FULL_PAYMENT': +0.20, 'NO_PAYMENT': -0.20},
        'SOFT_INTENT':   {'FULL_PAYMENT': +0.10, 'NO_PAYMENT': -0.10},
        'HARDSHIP':      {'PARTIAL_PAYMENT': +0.15, 'FULL_PAYMENT': -0.10, 'NO_PAYMENT': -0.05},
        'DISPUTE':       {'FULL_PAYMENT': -0.15, 'NO_PAYMENT': +0.15},
        'DEFLECTION':    {'FULL_PAYMENT': -0.10, 'NO_PAYMENT': +0.10},
        'AVOIDANCE':     {'FULL_PAYMENT': -0.20, 'NO_PAYMENT': +0.20},
    }

    if commitment_type in adjustments:
        for outcome, delta in adjustments[commitment_type].items():
            weights[outcome] = max(0.0, weights[outcome] + delta)

    # Normalise to sum to 1
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}

    r = random.random()
    cumulative = 0.0
    for outcome, prob in weights.items():
        cumulative += prob
        if r <= cumulative:
            return outcome
    return 'NO_PAYMENT'


def seed_outcomes(n: int = 150) -> None:
    """
    Mark the first N unactioned recommendations as actioned and assign synthetic outcomes.
    This seeds enough history for WARM mode to activate (threshold = 100).
    """
    db = get_connection()

    rows = db.execute("""
        SELECT r.recommendation_id, r.account_id, r.action_type,
               a.segment, p.propensity_score,
               ti.commitment_type
        FROM recommendations r
        JOIN accounts a ON r.account_id = a.account_id
        JOIN predictions p ON r.prediction_id = p.prediction_id
        LEFT JOIN transcript_intel ti ON r.account_id = ti.account_id
            AND ti.extracted_at = (
                SELECT MAX(ti2.extracted_at) FROM transcript_intel ti2
                WHERE ti2.account_id = r.account_id
            )
        WHERE r.actioned = 0
        ORDER BY p.propensity_score DESC
        LIMIT ?
    """, (n,)).fetchall()

    if not rows:
        print("No unactioned recommendations found. Run the pipeline first.")
        db.close()
        return

    updated = 0
    for row in rows:
        outcome = _simulate_outcome(
            row['segment'],
            row['commitment_type'],
            row['propensity_score'],
        )
        actioned_date = date.today() - timedelta(days=random.randint(30, 60))
        db.execute("""
            UPDATE recommendations
            SET actioned = 1,
                outcome = ?,
                recommended_at = ?
            WHERE recommendation_id = ?
        """, (outcome, actioned_date.isoformat(), row['recommendation_id']))
        updated += 1

    db.commit()
    db.close()
    print(f"Seeded {updated} outcomes. CF warm mode activates above 100 actioned outcomes.")


def update_outcomes(days_ago: int = 30) -> None:
    """
    Simulate payment outcomes for recommendations actioned ~days_ago days ago
    that still have no outcome recorded. Use in scheduled daily job.
    """
    db = get_connection()
    cutoff = (date.today() - timedelta(days=days_ago)).isoformat()

    rows = db.execute("""
        SELECT r.recommendation_id, r.account_id,
               a.segment, p.propensity_score,
               ti.commitment_type
        FROM recommendations r
        JOIN accounts a ON r.account_id = a.account_id
        JOIN predictions p ON r.prediction_id = p.prediction_id
        LEFT JOIN transcript_intel ti ON r.account_id = ti.account_id
            AND ti.extracted_at = (
                SELECT MAX(ti2.extracted_at) FROM transcript_intel ti2
                WHERE ti2.account_id = r.account_id
            )
        WHERE r.actioned = 1
          AND r.outcome IS NULL
          AND date(r.recommended_at) <= ?
    """, (cutoff,)).fetchall()

    if not rows:
        print(f"No unresolved actioned recommendations older than {days_ago} days.")
        db.close()
        return

    updated = 0
    for row in rows:
        outcome = _simulate_outcome(
            row['segment'],
            row['commitment_type'],
            row['propensity_score'],
        )
        db.execute(
            "UPDATE recommendations SET outcome = ? WHERE recommendation_id = ?",
            (outcome, row['recommendation_id']),
        )
        updated += 1

    db.commit()
    db.close()
    print(f"Recorded {updated} payment outcomes for recommendations actioned {days_ago}+ days ago.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Simulate payment outcomes for recommendations.")
    parser.add_argument('--mode', choices=['seed', 'update'], default='seed')
    parser.add_argument('--days-ago', type=int, default=30,
                        help="For update mode: flag recommendations older than N days as resolved.")
    parser.add_argument('--n', type=int, default=150,
                        help="For seed mode: number of outcomes to generate.")
    args = parser.parse_args()

    init_database()

    if args.mode == 'seed':
        seed_outcomes(args.n)
    else:
        update_outcomes(args.days_ago)
