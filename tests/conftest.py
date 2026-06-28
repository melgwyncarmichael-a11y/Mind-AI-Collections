"""
Isolated DB fixture for pipeline tests. Redirects the DB, model dir, and reports dir
to a tmp location so tests never touch the real collections.db or data/models/.
"""
import uuid
from datetime import date, datetime, timedelta

import pytest

import config.db_config as dbc
import layers.layer1_scoring.model_train as model_train
import agents.reporting_agent as reporting_agent


@pytest.fixture
def temp_env(tmp_path, monkeypatch):
    """Fresh schema-initialised DB + isolated model/report dirs."""
    monkeypatch.setattr(dbc, 'DB_PATH', tmp_path / "test.db")
    monkeypatch.setattr(model_train, 'MODEL_DIR', tmp_path / "models")
    monkeypatch.setattr(reporting_agent, 'REPORTS_DIR', tmp_path / "reports")
    dbc.init_database()
    return tmp_path


# --- seed helpers ------------------------------------------------------------
def insert_account(conn, account_id=None, tier='MEDIUM', balance=10000, dpd=45,
                   dti=0.4, dti_nd=0, missed=2, age=120, lines=4,
                   job='PROF', purpose='DebtCon', prop_value=80000):
    aid = account_id or f"ACC-{uuid.uuid4().hex[:8].upper()}"
    conn.execute("""
        INSERT INTO accounts (account_id, outstanding_balance, days_past_due, dti_ratio,
            dti_not_disclosed, missed_payments, account_age_months, credit_lines,
            segment, job_category, loan_purpose, property_value)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
    """, (aid, balance, dpd, dti, dti_nd, missed, age, lines, tier, job, purpose, prop_value))
    return aid


def seed_accounts_across_tiers(conn, per_tier=15):
    """Seed a class-balanced book so bootstrap training has both outcome classes."""
    ranges = {'LOW': (500, 4000, 10), 'MEDIUM': (5000, 15000, 45),
              'HIGH': (16000, 28000, 75), 'CRITICAL': (10000, 50000, 120)}
    ids = []
    for tier, (lo, hi, dpd) in ranges.items():
        for i in range(per_tier):
            bal = lo + (hi - lo) * i // per_tier
            ids.append(insert_account(conn, tier=tier, balance=bal, dpd=dpd))
    conn.commit()
    return ids


def insert_intel(conn, account_id, commitment='HARD_PROMISE', promise_kept=None,
                 promise_date=None, reliability=None, has_history=0,
                 avoidance=0.1, sentiment='STABLE',
                 model_version='deepseek-chat', extracted_at=None):
    tid = f"TRN-{uuid.uuid4().hex[:8].upper()}"
    conn.execute("INSERT OR IGNORE INTO transcripts (transcript_id, account_id, raw_text, source, processed)"
                 " VALUES (?,?,?,?,1)", (tid, account_id, 'x', '{}'))
    conn.execute("""
        INSERT INTO transcript_intel (intel_id, transcript_id, account_id,
            sentiment_opening, sentiment_midcall, sentiment_close, sentiment_trajectory,
            commitment_type, promise_amount, promise_date, promise_kept,
            call_dropped, topic_redirects, contact_avoidance_score, objection_type,
            objection_detail, agent_adherence_score, agent_empathy_score, strategy_appropriate,
            promise_reliability_index, has_promise_history, extracted_at, model_version,
            extraction_failed, raw_claude_output)
        VALUES (?,?,?, 'NEUTRAL','NEUTRAL',?,?, ?,?,?,?, 0,0,?, 'NONE',NULL, 0.7,0.6,1, ?,?, ?, ?, 0, NULL)
    """, (f"INT-{tid}", tid, account_id, sentiment, sentiment, commitment, None,
          promise_date, promise_kept, avoidance, reliability, has_history,
          extracted_at or datetime.now().isoformat(), model_version))
    conn.commit()
    return tid


def insert_prediction(conn, account_id, score=0.6, tier='HIGH'):
    pid = f"PRD-{uuid.uuid4().hex[:8].upper()}"
    conn.execute("""
        INSERT INTO predictions (prediction_id, account_id, propensity_score, risk_tier,
            best_channel, best_window_start, best_window_end, key_drivers, model_version,
            prediction_date)
        VALUES (?,?,?,?, 'OUTBOUND_CALL', 9, 17, '[]', 'TEST', date('now'))
    """, (pid, account_id, score, tier))
    conn.commit()
    return pid


def insert_recommendation(conn, account_id, prediction_id, action='OUTBOUND_CALL',
                          rank=1, actioned=0, outcome=None, mode='COLD'):
    rid = f"REC-{uuid.uuid4().hex[:8].upper()}"
    conn.execute("""
        INSERT INTO recommendations (recommendation_id, account_id, prediction_id, action_type,
            action_rationale, priority_rank, confidence_score, actioned, outcome, selection_mode)
        VALUES (?,?,?,?, 'why', ?, 0.8, ?, ?, ?)
    """, (rid, account_id, prediction_id, action, rank, actioned, outcome, mode))
    conn.commit()
    return rid


def past(days):
    return (date.today() - timedelta(days=days)).isoformat()
