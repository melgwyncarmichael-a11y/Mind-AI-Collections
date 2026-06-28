"""
History cohort generator — gives a subset of accounts a PRIOR promise track record
so the history-dependent Phase 2 features stop being inert:

    promise_reliability_index   (kept / total prior promises)
    has_promise_history         (0 → 1)

Why this exists
---------------
generate_transcripts picks accounts at random, so only ~7 accounts end up with more
than one interaction by chance — not enough for the model to ever learn from promise
history. This script deliberately selects ~30 accounts that already have a current
transcript and back-fills 1–2 PRIOR promise calls with a known kept/broken outcome,
spread across three reliability profiles so the signal varies:

    broken   (~40%)  promise_kept = 0        → reliability 0.0
    mixed    (~30%)  one kept, one broken    → reliability ~0.5
    reliable (~30%)  promise_kept = 1        → reliability 1.0

The prior rows are dated 35–70 days ago and flagged model_version='SYNTHETIC_HISTORY'
(honest: these are simulated, not LLM-extracted). After inserting priors, the account's
*current* intel row is updated with the recomputed promise_reliability_index /
has_promise_history (that's the row the feature vector reads).

Usage:
    python -m synthetic_generation.generate_history_cohort --n 30
"""

import argparse
import random
import uuid
from datetime import date, datetime, timedelta

from config.db_config import get_connection
from layers.layer2_intel.extraction import calculate_promise_reliability_index

HISTORY_TAG = 'SYNTHETIC_HISTORY'

# Bias toward tiers where collections effort actually concentrates.
TIER_WEIGHTS = {'LOW': 0.10, 'MEDIUM': 0.30, 'HIGH': 0.35, 'CRITICAL': 0.25}

PROFILES = (['broken'] * 4) + (['mixed'] * 3) + (['reliable'] * 3)  # 40/30/30


def _eligible_accounts(db) -> list[dict]:
    """Accounts that already have a current, successfully-extracted transcript."""
    rows = db.execute("""
        SELECT DISTINCT a.account_id, a.segment
        FROM accounts a
        JOIN transcript_intel ti ON ti.account_id = a.account_id
        WHERE ti.extraction_failed = 0
          AND ti.model_version != ?
          AND NOT EXISTS (
              SELECT 1 FROM transcript_intel h
              WHERE h.account_id = a.account_id AND h.model_version = ?
          )
    """, (HISTORY_TAG, HISTORY_TAG)).fetchall()
    return [dict(r) for r in rows]


def _weighted_sample(accounts: list[dict], n: int) -> list[dict]:
    """Sample n accounts, biased by tier weight, without replacement."""
    pool = accounts[:]
    chosen = []
    while pool and len(chosen) < n:
        weights = [TIER_WEIGHTS.get(a['segment'], 0.1) for a in pool]
        pick = random.choices(pool, weights=weights, k=1)[0]
        chosen.append(pick)
        pool.remove(pick)
    return chosen


def _insert_prior_promise(db, account_id: str, kept: int, days_ago: int) -> None:
    """One prior promise interaction + transcript + intel row, dated in the past."""
    interaction_id = f"INT-HIST-{uuid.uuid4().hex[:8].upper()}"
    transcript_id = f"TRN-HIST-{uuid.uuid4().hex[:8].upper()}"
    intel_id = f"INT-{transcript_id}"
    past = date.today() - timedelta(days=days_ago)
    promised = past + timedelta(days=3)          # promised shortly after the call
    extracted_at = datetime.now() - timedelta(days=days_ago)

    db.execute("""
        INSERT OR IGNORE INTO interactions
            (interaction_id, account_id, channel, contact_date, contact_outcome, agent_id, duration_seconds)
        VALUES (?, ?, 'PHONE', ?, 'CONNECTED', 'AGENT-HIST', 300)
    """, (interaction_id, account_id, past.isoformat()))

    db.execute("""
        INSERT OR IGNORE INTO transcripts
            (transcript_id, interaction_id, account_id, raw_text, source, processed)
        VALUES (?, ?, ?, '[simulated prior promise call]', '{"source":"history_cohort"}', 1)
    """, (transcript_id, interaction_id, account_id))

    db.execute("""
        INSERT OR IGNORE INTO transcript_intel (
            intel_id, transcript_id, account_id,
            sentiment_opening, sentiment_midcall, sentiment_close, sentiment_trajectory,
            commitment_type, promise_amount, promise_date, promise_kept,
            call_dropped, topic_redirects, contact_avoidance_score,
            objection_type, objection_detail,
            agent_adherence_score, agent_empathy_score, strategy_appropriate,
            promise_reliability_index, has_promise_history,
            extracted_at, model_version, extraction_failed, raw_claude_output
        ) VALUES (
            ?, ?, ?,
            'NEUTRAL', 'NEUTRAL', 'POSITIVE', 'STABLE',
            'HARD_PROMISE', 100.0, ?, ?,
            0, 0, 0.1,
            'NONE', NULL,
            0.8, 0.7, 1,
            NULL, 0,
            ?, ?, 0, NULL
        )
    """, (intel_id, transcript_id, account_id, promised.isoformat(), kept,
          extracted_at.isoformat(), HISTORY_TAG))


def _update_current_row(db, account_id: str) -> tuple:
    """Recompute PRI from the new priors and write it onto the current (latest) intel row."""
    pri, has_history = calculate_promise_reliability_index(account_id, db)
    db.execute("""
        UPDATE transcript_intel
        SET promise_reliability_index = ?, has_promise_history = ?
        WHERE account_id = ?
          AND model_version != ?
          AND extraction_failed = 0
          AND extracted_at = (
              SELECT MAX(extracted_at) FROM transcript_intel
              WHERE account_id = ? AND model_version != ? AND extraction_failed = 0
          )
    """, (pri, has_history, account_id, HISTORY_TAG, account_id, HISTORY_TAG))
    return pri, has_history


def generate_history_cohort(n: int = 30) -> None:
    db = get_connection()
    eligible = _eligible_accounts(db)
    if not eligible:
        print("No eligible accounts (need current transcripts first). Run generate_transcripts.")
        db.close()
        return

    cohort = _weighted_sample(eligible, min(n, len(eligible)))
    print(f"Building history for {len(cohort)} accounts (of {len(eligible)} eligible)...\n")

    summary = {'broken': 0, 'mixed': 0, 'reliable': 0}
    for acct in cohort:
        profile = random.choice(PROFILES)
        summary[profile] += 1

        if profile == 'broken':
            promises = [0]                                   # one broken
        elif profile == 'reliable':
            promises = [1]                                   # one kept
        else:  # mixed
            promises = [1, 0]                                # one each

        for i, kept in enumerate(promises):
            _insert_prior_promise(db, acct['account_id'], kept, days_ago=45 + i * 20)

        pri, has_hist = _update_current_row(db, acct['account_id'])
        print(f"  {acct['account_id']} [{acct['segment']:8}] {profile:8} "
              f"-> reliability={pri if pri is not None else '—'} has_history={has_hist}")

    db.commit()
    db.close()
    print(f"\nDone. Profiles: {summary}")
    print("Phase 2 features promise_reliability_index / has_promise_history now vary across the population.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate a prior-promise history cohort.")
    parser.add_argument('--n', type=int, default=30, help="cohort size")
    args = parser.parse_args()
    generate_history_cohort(args.n)
