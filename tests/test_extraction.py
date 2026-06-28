"""Extraction / ingestion path — the most failure-prone code (JSON parse, fences, fallback).

The LLM is stubbed via monkeypatch, so these run offline. extract_transcript_intel looks up
`complete` as a module global, so patching layers.layer2_intel.extraction.complete works for
both the function and the ingestion agent that calls it.
"""
import json

import layers.layer2_intel.extraction as extraction
from layers.layer2_intel.extraction import extract_transcript_intel
from config.db_config import get_connection
from agents.ingestion_agent import ingestion_agent
from tests.conftest import insert_account

VALID = {
    "sentiment_opening": "NEUTRAL", "sentiment_midcall": "NEGATIVE", "sentiment_close": "NEUTRAL",
    "sentiment_trajectory": "DETERIORATING", "commitment_type": "AVOIDANCE",
    "promise_amount": None, "promise_date": None, "call_dropped": True, "topic_redirects": 5,
    "contact_avoidance_score": 0.8, "objection_type": "AVOIDANCE", "objection_detail": "refused",
    "agent_adherence_score": 0.7, "agent_empathy_score": 0.6, "strategy_appropriate": True,
}


def test_extraction_valid_json(monkeypatch):
    monkeypatch.setattr(extraction, 'complete', lambda **kw: json.dumps(VALID))
    out = extract_transcript_intel("transcript text", "ACC-1", "TRN-1")
    assert out['extraction_failed'] == 0
    assert out['commitment_type'] == 'AVOIDANCE'
    assert out['call_dropped'] == 1            # bool coerced to int
    assert out['strategy_appropriate'] == 1


def test_extraction_strips_json_fences(monkeypatch):
    # DeepSeek often wraps JSON in ```json fences — must still parse.
    fenced = "```json\n" + json.dumps(VALID) + "\n```"
    monkeypatch.setattr(extraction, 'complete', lambda **kw: fenced)
    out = extract_transcript_intel("t", "ACC-1", "TRN-1")
    assert out['extraction_failed'] == 0
    assert out['commitment_type'] == 'AVOIDANCE'


def test_extraction_bad_json_flags_failure(monkeypatch):
    monkeypatch.setattr(extraction, 'complete', lambda **kw: "this is not json")
    out = extract_transcript_intel("t", "ACC-1", "TRN-1")
    assert out['extraction_failed'] == 1
    assert out['raw_claude_output'] == "this is not json"   # preserved for debugging


def test_extraction_missing_keys_flags_failure(monkeypatch):
    monkeypatch.setattr(extraction, 'complete', lambda **kw: json.dumps({"commitment_type": "HARDSHIP"}))
    out = extract_transcript_intel("t", "ACC-1", "TRN-1")
    assert out['extraction_failed'] == 1


def test_ingestion_agent_processes_a_transcript(temp_env, monkeypatch):
    monkeypatch.setattr(extraction, 'complete', lambda **kw: json.dumps(VALID))
    conn = get_connection()
    aid = insert_account(conn)
    conn.execute("INSERT INTO transcripts (transcript_id, account_id, raw_text, source, processed)"
                 " VALUES ('TRN-X', ?, 'hello', '{}', 0)", (aid,))
    conn.commit()
    conn.close()

    state = {'errors': [], 'token_usage': {}, 'metrics': {}}
    ingestion_agent(state)
    assert state['metrics']['transcripts_processed'] == 1
    assert state['metrics']['transcripts_failed'] == 0

    conn = get_connection()
    intel = conn.execute("SELECT * FROM transcript_intel WHERE account_id=?", (aid,)).fetchone()
    processed = conn.execute("SELECT processed FROM transcripts WHERE transcript_id='TRN-X'").fetchone()
    conn.close()
    assert intel is not None and intel['commitment_type'] == 'AVOIDANCE'
    assert processed['processed'] == 1


def test_ingestion_marks_failed_extraction(temp_env, monkeypatch):
    monkeypatch.setattr(extraction, 'complete', lambda **kw: "garbage not json")
    conn = get_connection()
    aid = insert_account(conn)
    conn.execute("INSERT INTO transcripts (transcript_id, account_id, raw_text, source, processed)"
                 " VALUES ('TRN-Y', ?, 'hello', '{}', 0)", (aid,))
    conn.commit()
    conn.close()

    state = {'errors': [], 'token_usage': {}, 'metrics': {}}
    ingestion_agent(state)
    assert state['metrics']['transcripts_failed'] == 1

    conn = get_connection()
    processed = conn.execute("SELECT processed FROM transcripts WHERE transcript_id='TRN-Y'").fetchone()
    conn.close()
    assert processed['processed'] == -1        # -1 = failed
