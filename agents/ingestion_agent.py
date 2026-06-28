from config.db_config import get_connection
from layers.layer2_intel.extraction import (
    extract_transcript_intel,
    calculate_promise_reliability_index,
    insert_transcript_intel,
    mark_transcript_processed,
)


def ingestion_agent(state: dict) -> dict:
    """
    Fetches unprocessed transcripts from DB, extracts behavioral signals via Claude,
    updates promise_reliability_index and has_promise_history, stores results.

    Agents query the DB directly — state carries only completion flags and metrics.
    Token usage is estimated from transcript length (no exact count from API in this version).
    """
    db = get_connection()
    processed_count = 0
    failed_count = 0

    unprocessed = db.execute(
        "SELECT * FROM transcripts WHERE processed = 0"
    ).fetchall()

    for transcript in unprocessed:
        t = dict(transcript)
        try:
            intel = extract_transcript_intel(
                transcript_text=t['raw_text'],
                account_id=t['account_id'],
                transcript_id=t['transcript_id'],
            )

            if intel.get('extraction_failed'):
                mark_transcript_processed(db, t['transcript_id'], failed=True)
                failed_count += 1
                state['errors'].append(
                    f"Extraction failed for {t['transcript_id']} — raw output preserved"
                )
                continue

            pri, has_history = calculate_promise_reliability_index(t['account_id'], db)
            intel['promise_reliability_index'] = pri
            intel['has_promise_history'] = has_history

            insert_transcript_intel(db, intel)
            mark_transcript_processed(db, t['transcript_id'], failed=False)

            # Rough token estimate: system_prompt(350) + transcript + output(300)
            estimated_tokens = 350 + len(t['raw_text'].split()) + 300
            state['token_usage']['ingestion'] = (
                state['token_usage'].get('ingestion', 0) + estimated_tokens
            )
            processed_count += 1

        except Exception as e:
            mark_transcript_processed(db, t['transcript_id'], failed=True)
            failed_count += 1
            state['errors'].append(f"Ingestion error {t['transcript_id']}: {e}")

    state['intel_complete'] = True
    state['metrics']['transcripts_processed'] = processed_count
    state['metrics']['transcripts_failed'] = failed_count
    db.close()
    return state
