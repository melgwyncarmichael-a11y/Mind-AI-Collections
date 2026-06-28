import json
import sqlite3
from datetime import datetime, date
from typing import Optional

from config.agent_config import MODELS, TOKEN_BUDGETS
from config.llm_client import complete
from layers.layer2_intel.prompts import EXTRACTION_SYSTEM_PROMPT

REQUIRED_KEYS = {
    'sentiment_opening', 'sentiment_midcall', 'sentiment_close', 'sentiment_trajectory',
    'commitment_type', 'promise_amount', 'promise_date', 'call_dropped', 'topic_redirects',
    'contact_avoidance_score', 'objection_type', 'objection_detail',
    'agent_adherence_score', 'agent_empathy_score', 'strategy_appropriate',
}


def _strip_json_fences(raw: str) -> str:
    """
    DeepSeek-V3 often wraps JSON in ```json ... ``` fences despite the JSON-only
    instruction. Strip a leading/trailing fenced block so these parse cleanly
    instead of being marked extraction_failed. No-op for already-clean output.
    """
    text = raw.strip()
    if text.startswith('```'):
        # drop the opening fence line (``` or ```json) and the closing fence
        text = text.split('\n', 1)[-1] if '\n' in text else text
        if text.rstrip().endswith('```'):
            text = text.rstrip()[:-3]
    return text.strip()


def extract_transcript_intel(
    transcript_text: str,
    account_id: str,
    transcript_id: str,
) -> dict:
    """
    Send transcript to the LLM for behavioral signal extraction.
    Returns structured dict ready for SQL insert, or an extraction_failed dict on bad JSON.
    """
    raw = complete(
        model=MODELS['extraction'],
        system=EXTRACTION_SYSTEM_PROMPT,
        user=f'Extract behavioral signals from this transcript:\n\n{transcript_text}',
        max_tokens=TOKEN_BUDGETS['extraction_max_tokens'],
    )

    try:
        intel = json.loads(_strip_json_fences(raw))
    except json.JSONDecodeError as e:
        # Preserve raw output so the system prompt can be debugged
        return {
            'transcript_id': transcript_id,
            'account_id': account_id,
            'extraction_failed': 1,
            'raw_claude_output': raw,
            'extracted_at': datetime.now().isoformat(),
            'model_version': MODELS['extraction'],
        }

    missing = REQUIRED_KEYS - set(intel.keys())
    if missing:
        return {
            'transcript_id': transcript_id,
            'account_id': account_id,
            'extraction_failed': 1,
            'raw_claude_output': raw,
            'extracted_at': datetime.now().isoformat(),
            'model_version': MODELS['extraction'],
        }

    intel['transcript_id'] = transcript_id
    intel['account_id'] = account_id
    intel['extracted_at'] = datetime.now().isoformat()
    intel['model_version'] = MODELS['extraction']
    intel['extraction_failed'] = 0
    intel['raw_claude_output'] = raw
    intel['call_dropped'] = int(bool(intel['call_dropped']))
    intel['strategy_appropriate'] = int(bool(intel['strategy_appropriate']))

    return intel


def calculate_promise_reliability_index(
    account_id: str,
    db_conn: sqlite3.Connection,
) -> tuple[Optional[float], int]:
    """
    Returns (reliability_index, has_promise_history).

    reliability_index is NULL (None) when no resolved promises exist — not 0.5.
    Absence of promise history is encoded as has_promise_history=0, which the
    propensity model treats as its own binary signal (mirrors dti_not_disclosed logic).
    """
    row = db_conn.execute("""
        SELECT
            COUNT(*) AS total_promises,
            SUM(CASE WHEN promise_kept = 1 THEN 1 ELSE 0 END) AS kept
        FROM transcript_intel
        WHERE account_id = ?
          AND commitment_type IN ('HARD_PROMISE', 'SOFT_INTENT')
          AND promise_date < date('now')
          AND promise_kept IS NOT NULL
          AND extraction_failed = 0
    """, (account_id,)).fetchone()

    total = row['total_promises'] if row else 0
    if total == 0:
        return None, 0

    kept = row['kept'] or 0
    return round(kept / total, 3), 1


def insert_transcript_intel(db_conn: sqlite3.Connection, intel: dict) -> None:
    intel_id = f"INT-{intel['transcript_id']}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    db_conn.execute("""
        INSERT OR REPLACE INTO transcript_intel (
            intel_id, transcript_id, account_id,
            sentiment_opening, sentiment_midcall, sentiment_close, sentiment_trajectory,
            commitment_type, promise_amount, promise_date, promise_kept,
            call_dropped, topic_redirects, contact_avoidance_score,
            objection_type, objection_detail,
            agent_adherence_score, agent_empathy_score, strategy_appropriate,
            promise_reliability_index, has_promise_history,
            extracted_at, model_version, extraction_failed, raw_claude_output
        ) VALUES (
            :intel_id, :transcript_id, :account_id,
            :sentiment_opening, :sentiment_midcall, :sentiment_close, :sentiment_trajectory,
            :commitment_type, :promise_amount, :promise_date, NULL,
            :call_dropped, :topic_redirects, :contact_avoidance_score,
            :objection_type, :objection_detail,
            :agent_adherence_score, :agent_empathy_score, :strategy_appropriate,
            :promise_reliability_index, :has_promise_history,
            :extracted_at, :model_version, :extraction_failed, :raw_claude_output
        )
    """, {**intel, 'intel_id': intel_id})
    db_conn.commit()


def mark_transcript_processed(db_conn: sqlite3.Connection, transcript_id: str, failed: bool = False) -> None:
    status = -1 if failed else 1
    db_conn.execute(
        "UPDATE transcripts SET processed = ? WHERE transcript_id = ?",
        (status, transcript_id),
    )
    db_conn.commit()
