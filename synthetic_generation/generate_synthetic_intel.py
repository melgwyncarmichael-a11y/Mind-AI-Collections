"""
Synthetic transcript-intel generator — scales Phase 2 coverage WITHOUT LLM calls.

Extraction is already validated at 100% (80/80 on real DeepSeek transcripts), so for
the modelling experiment we don't need more call *text* — we need more accounts whose
transcript *features* are populated. This synthesises realistic transcript_intel rows
drawn from per-tier commitment distributions, with avoidance and sentiment correlated
to commitment the way real extraction produces them.

Rows are tagged model_version='SYNTHETIC_INTEL' (honest: feature-level synthetic, not
LLM-extracted). The 80 real transcripts remain as the extraction-quality evidence.

Usage:
    python -m synthetic_generation.generate_synthetic_intel --coverage 300
"""

import argparse
import random
import uuid
from datetime import date, datetime, timedelta

from config.db_config import get_connection

SYNTHETIC_TAG = 'SYNTHETIC_INTEL'
HISTORY_TAG = 'SYNTHETIC_HISTORY'

# Commitment mix conditional on tier (mirrors the generation matrix's intent:
# healthier tiers promise more, distressed tiers avoid/dispute more).
TIER_COMMITMENT_DIST = {
    'LOW':      {'HARD_PROMISE': .35, 'SOFT_INTENT': .30, 'DEFLECTION': .20, 'DISPUTE': .15},
    'MEDIUM':   {'HARD_PROMISE': .20, 'SOFT_INTENT': .25, 'DEFLECTION': .25, 'HARDSHIP': .20, 'DISPUTE': .10},
    'HIGH':     {'SOFT_INTENT': .20, 'DEFLECTION': .25, 'DISPUTE': .15, 'AVOIDANCE': .25, 'HARDSHIP': .15},
    'CRITICAL': {'DEFLECTION': .20, 'DISPUTE': .15, 'HARDSHIP': .25, 'AVOIDANCE': .40},
}

# Avoidance score range by commitment (AVOIDANCE high, HARD_PROMISE low).
AVOIDANCE_BY_COMMIT = {
    'HARD_PROMISE': (0.00, 0.20), 'SOFT_INTENT': (0.10, 0.30), 'DEFLECTION': (0.40, 0.65),
    'DISPUTE': (0.30, 0.60), 'HARDSHIP': (0.20, 0.45), 'AVOIDANCE': (0.70, 0.95),
}

SENTIMENT_BY_COMMIT = {
    'HARD_PROMISE': ['IMPROVING', 'STABLE'], 'SOFT_INTENT': ['STABLE', 'IMPROVING'],
    'DEFLECTION': ['STABLE', 'VOLATILE'], 'DISPUTE': ['VOLATILE', 'DETERIORATING'],
    'HARDSHIP': ['DETERIORATING', 'VOLATILE', 'IMPROVING'], 'AVOIDANCE': ['DETERIORATING', 'VOLATILE'],
}


def _sample_commitment(tier: str) -> str:
    dist = TIER_COMMITMENT_DIST.get(tier, TIER_COMMITMENT_DIST['MEDIUM'])
    return random.choices(list(dist.keys()), weights=list(dist.values()), k=1)[0]


def _current_intel_count(db) -> int:
    return db.execute(f"""
        SELECT COUNT(DISTINCT account_id) FROM transcript_intel
        WHERE extraction_failed = 0 AND model_version != '{HISTORY_TAG}'
    """).fetchone()[0]


def _accounts_without_intel(db) -> list[dict]:
    rows = db.execute(f"""
        SELECT a.account_id, a.segment FROM accounts a
        WHERE NOT EXISTS (
            SELECT 1 FROM transcript_intel ti
            WHERE ti.account_id = a.account_id
              AND ti.extraction_failed = 0 AND ti.model_version != '{HISTORY_TAG}')
    """).fetchall()
    return [dict(r) for r in rows]


def _insert_synth_intel(db, account_id: str, tier: str) -> None:
    commitment = _sample_commitment(tier)
    lo, hi = AVOIDANCE_BY_COMMIT[commitment]
    avoidance = round(random.uniform(lo, hi), 2)
    sentiment = random.choice(SENTIMENT_BY_COMMIT[commitment])
    redirects = random.randint(3, 8) if commitment in ('DEFLECTION', 'AVOIDANCE') else random.randint(0, 3)
    dropped = 1 if (commitment == 'AVOIDANCE' and random.random() < 0.4) else 0

    promised = (date.today() + timedelta(days=random.randint(3, 14))).isoformat() \
        if commitment in ('HARD_PROMISE', 'SOFT_INTENT') else None
    amount = round(random.uniform(50, 800), 2) if commitment == 'HARD_PROMISE' else None

    iid = f"INT-SYI-{uuid.uuid4().hex[:8].upper()}"
    tid = f"TRN-SYI-{uuid.uuid4().hex[:8].upper()}"
    intel_id = f"INT-{tid}"

    db.execute("""INSERT OR IGNORE INTO interactions
        (interaction_id, account_id, channel, contact_date, contact_outcome, agent_id, duration_seconds)
        VALUES (?, ?, 'PHONE', date('now'), 'CONNECTED', 'AGENT-SYN', 360)""",
        (iid, account_id))
    db.execute("""INSERT OR IGNORE INTO transcripts
        (transcript_id, interaction_id, account_id, raw_text, source, processed)
        VALUES (?, ?, ?, '[synthetic intel — no transcript text]', '{"source":"synthetic_intel"}', 1)""",
        (tid, iid, account_id))
    db.execute("""INSERT OR IGNORE INTO transcript_intel (
            intel_id, transcript_id, account_id,
            sentiment_opening, sentiment_midcall, sentiment_close, sentiment_trajectory,
            commitment_type, promise_amount, promise_date, promise_kept,
            call_dropped, topic_redirects, contact_avoidance_score,
            objection_type, objection_detail,
            agent_adherence_score, agent_empathy_score, strategy_appropriate,
            promise_reliability_index, has_promise_history,
            extracted_at, model_version, extraction_failed, raw_claude_output)
        VALUES (?, ?, ?, 'NEUTRAL','NEUTRAL',?,?, ?,?,?, NULL,
                ?,?,?, ?,NULL, 0.7,0.6,1, NULL,0, ?, ?, 0, NULL)""",
        (intel_id, tid, account_id, sentiment, sentiment,
         commitment, amount, promised,
         dropped, redirects, avoidance,
         commitment if commitment in ('HARDSHIP', 'DISPUTE', 'AVOIDANCE') else 'NONE',
         datetime.now().isoformat(), SYNTHETIC_TAG))


def ensure_coverage(target: int) -> None:
    db = get_connection()
    current = _current_intel_count(db)
    if current >= target:
        print(f"Already {current} transcript-bearing accounts (>= {target}). Nothing to add.")
        db.close()
        return

    need = target - current
    pool = _accounts_without_intel(db)
    random.shuffle(pool)
    add = pool[:need]
    print(f"{current} accounts have a current call; synthesising {len(add)} more -> target {target}.")

    mix = {}
    for acct in add:
        _insert_synth_intel(db, acct['account_id'], acct['segment'])
        mix[acct['segment']] = mix.get(acct['segment'], 0) + 1
    db.commit()
    final = _current_intel_count(db)
    db.close()
    print(f"Added by tier: {mix}")
    print(f"Transcript-bearing accounts now: {final}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Scale Phase 2 coverage via synthetic intel.")
    parser.add_argument('--coverage', type=int, default=300, help="target transcript-bearing accounts")
    args = parser.parse_args()
    ensure_coverage(args.coverage)
