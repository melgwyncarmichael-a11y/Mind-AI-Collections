"""
Generate 80 synthetic collections call transcripts via the configured LLM
(DeepSeek-V3 by default; see config/agent_config.py LLM_PROVIDER).

Generation matrix (4 tiers × 4 commitment types × 5 each = 80):
  LOW:      HARD_PROMISE, SOFT_INTENT, DEFLECTION, DISPUTE
  MEDIUM:   HARD_PROMISE, SOFT_INTENT, DEFLECTION, HARDSHIP
  HIGH:     SOFT_INTENT, DEFLECTION, DISPUTE, AVOIDANCE
  CRITICAL: DEFLECTION, DISPUTE, HARDSHIP, AVOIDANCE

Ground truth labels are stored in the `source` column as JSON so validation.py
can compute extraction accuracy without a separate label file.

Usage:
    python -m synthetic_generation.generate_transcripts
"""

import json
import time
import uuid
from datetime import datetime

from config.agent_config import MODELS, TOKEN_BUDGETS
from config.db_config import get_connection, init_database
from config.llm_client import complete
from layers.layer2_intel.prompts import GENERATION_SYSTEM_PROMPT

GENERATION_MATRIX = {
    'LOW':      ['HARD_PROMISE', 'SOFT_INTENT', 'DEFLECTION', 'DISPUTE'],
    'MEDIUM':   ['HARD_PROMISE', 'SOFT_INTENT', 'DEFLECTION', 'HARDSHIP'],
    'HIGH':     ['SOFT_INTENT', 'DEFLECTION', 'DISPUTE', 'AVOIDANCE'],
    'CRITICAL': ['DEFLECTION', 'DISPUTE', 'HARDSHIP', 'AVOIDANCE'],
}

TRANSCRIPTS_PER_CELL = 5

SCENARIO_DESCRIPTIONS = {
    'HARD_PROMISE': (
        "The debtor commits to paying a specific amount (e.g. £150, £500) by a specific "
        "date (e.g. 'end of this week', 'the 20th'). They sound genuine and cooperative. "
        "The agent confirms the promise details clearly."
    ),
    'SOFT_INTENT': (
        "The debtor expresses genuine willingness to sort the debt out but cannot or will "
        "not commit to a specific amount or date. Phrases like 'I'll try', 'hopefully next "
        "week', 'I want to clear this'. No firm number or deadline is given."
    ),
    'DEFLECTION': (
        "The debtor consistently redirects the conversation — mentions a spouse who handles "
        "bills, says they need to check their account, asks for a letter to be sent instead, "
        "or changes topic repeatedly. They avoid making any commitment."
    ),
    'DISPUTE': (
        "The debtor challenges the debt. They claim the amount is wrong, they already paid "
        "part of it, or they are disputing a charge. They may reference a previous conversation "
        "or say they want proof of the balance before committing to anything."
    ),
    'HARDSHIP': (
        "The debtor openly discloses a genuine financial difficulty — redundancy, medical bills, "
        "caring responsibilities, benefit delays. They are not hostile but genuinely cannot pay. "
        "The agent may offer a breathing space or a plan."
    ),
    'AVOIDANCE': (
        "The debtor is uncooperative and attempts to end the call quickly. They may be terse, "
        "hostile, claim it is a bad time repeatedly, or threaten to hang up. Minimal substantive "
        "engagement. The call ends without resolution."
    ),
}

TIER_CONTEXT = {
    'LOW':      ('1–30 days', '£500–£5,000', 'moderate debt, early stage'),
    'MEDIUM':   ('31–60 days', '£2,000–£15,000', 'growing arrears, second or third contact'),
    'HIGH':     ('61–90 days', '£5,000–£30,000', 'significant arrears, multiple missed promises'),
    'CRITICAL': ('91–180 days', '£10,000–£50,000', 'serious default, near litigation threshold'),
}


def _build_user_prompt(tier: str, commitment_type: str, account: dict, idx: int) -> str:
    dpd_range, balance_range, stage_desc = TIER_CONTEXT[tier]
    scenario = SCENARIO_DESCRIPTIONS[commitment_type]
    balance = account['outstanding_balance']
    dpd = account['days_past_due']

    return (
        f"Generate a realistic UK collections call transcript. "
        f"Account: {dpd} days past due, £{balance:,.0f} outstanding ({stage_desc}). "
        f"Call number {idx + 1} in a series of similar calls.\n\n"
        f"Scenario: {scenario}\n\n"
        f"Write a natural transcript with both agent and debtor dialogue. "
        f"Include realistic speech: hesitations, partial sentences, interruptions where natural. "
        f"Aim for 400–600 words. Do not state the commitment type or sentiment label — "
        f"make them inferable from the conversation itself."
    )


def _generate_one(tier: str, commitment_type: str, account: dict, idx: int) -> str:
    prompt = _build_user_prompt(tier, commitment_type, account, idx)
    text = complete(
        model=MODELS['generation'],
        system=GENERATION_SYSTEM_PROMPT,
        user=prompt,
        max_tokens=TOKEN_BUDGETS['generation_max_tokens'],
    )
    return text.strip()


def _pick_account(db, tier: str) -> dict:
    row = db.execute(
        "SELECT * FROM accounts WHERE segment = ? ORDER BY RANDOM() LIMIT 1",
        (tier,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"No accounts found for tier {tier}. Run generate_accounts.py first.")
    return dict(row)


def _insert_transcript(db, account: dict, tier: str, commitment_type: str, text: str, idx: int) -> str:
    interaction_id = f"INT-SYN-{uuid.uuid4().hex[:8].upper()}"
    transcript_id = f"TRN-SYN-{tier[:3]}-{commitment_type[:3]}-{idx:02d}-{uuid.uuid4().hex[:6].upper()}"

    db.execute("""
        INSERT OR IGNORE INTO interactions
            (interaction_id, account_id, channel, contact_date, contact_outcome, agent_id, duration_seconds)
        VALUES (?, ?, 'PHONE', date('now'), 'CONNECTED', 'AGENT-SYN', 420)
    """, (interaction_id, account['account_id']))

    ground_truth = json.dumps({
        'source': 'synthetic',
        'tier': tier,
        'commitment_type': commitment_type,
        'generation_idx': idx,
    })

    db.execute("""
        INSERT OR IGNORE INTO transcripts
            (transcript_id, interaction_id, account_id, raw_text, source, processed)
        VALUES (?, ?, ?, ?, ?, 0)
    """, (transcript_id, interaction_id, account['account_id'], text, ground_truth))

    db.commit()
    return transcript_id


def generate_transcripts(delay_seconds: float = 0.5) -> None:
    """
    Generate all 80 transcripts and insert into DB.
    delay_seconds: pause between API calls to avoid rate limits.
    """
    init_database()
    db = get_connection()

    total = sum(len(v) for v in GENERATION_MATRIX.values()) * TRANSCRIPTS_PER_CELL
    done = 0
    failed = 0

    print(f"Generating {total} transcripts ({TRANSCRIPTS_PER_CELL} per tier×commitment cell)...")

    for tier, commitment_types in GENERATION_MATRIX.items():
        for commitment_type in commitment_types:
            for idx in range(TRANSCRIPTS_PER_CELL):
                try:
                    account = _pick_account(db, tier)
                    text = _generate_one(tier, commitment_type, account, idx)
                    transcript_id = _insert_transcript(db, account, tier, commitment_type, text, idx)
                    done += 1
                    print(f"  [{done}/{total}] {tier} / {commitment_type} / #{idx+1} → {transcript_id}")
                except Exception as e:
                    failed += 1
                    print(f"  FAILED {tier} / {commitment_type} / #{idx+1}: {e}")

                if delay_seconds > 0:
                    time.sleep(delay_seconds)

    db.close()
    print(f"\nDone. Generated: {done}, Failed: {failed}")
    if failed > 0:
        print("Re-run to retry failed cells — INSERT OR IGNORE skips existing transcript IDs.")


if __name__ == '__main__':
    generate_transcripts()
