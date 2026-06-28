"""DB-path tests: schema, connection, round-trips, promise reliability, phase-2 features, CF mode."""
from config.db_config import get_connection
from config.model_config import PHASE2_FEATURES, COMMITMENT_TYPE_ORDINAL
from layers.layer1_scoring.feature_engineering import build_feature_vector
from layers.layer2_intel.extraction import calculate_promise_reliability_index
from layers.layer3_recommendation.collaborative_filter import (
    is_cold_start, count_actioned_outcomes, recommend_treatment,
)
from tests.conftest import insert_account, insert_intel, insert_prediction, insert_recommendation, past

EXPECTED_TABLES = {
    'accounts', 'interactions', 'transcripts', 'transcript_intel', 'predictions',
    'recommendations', 'model_versions', 'pipeline_runs',
}


def test_schema_creates_all_tables(temp_env):
    conn = get_connection()
    names = {r['name'] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    conn.close()
    assert EXPECTED_TABLES.issubset(names)


def test_foreign_keys_enabled(temp_env):
    conn = get_connection()
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    conn.close()


def test_account_roundtrip(temp_env):
    conn = get_connection()
    aid = insert_account(conn, balance=12345, tier='HIGH')
    conn.commit()
    row = conn.execute("SELECT * FROM accounts WHERE account_id=?", (aid,)).fetchone()
    conn.close()
    assert row['outstanding_balance'] == 12345
    assert row['segment'] == 'HIGH'


def test_promise_reliability_no_history_returns_none(temp_env):
    conn = get_connection()
    aid = insert_account(conn)
    pri, has_history = calculate_promise_reliability_index(aid, conn)
    conn.close()
    assert pri is None and has_history == 0     # NULL, not 0.5 — absence is its own signal


def test_promise_reliability_with_history(temp_env):
    conn = get_connection()
    aid = insert_account(conn)
    # two resolved past promises: one kept, one broken -> reliability 0.5
    insert_intel(conn, aid, commitment='HARD_PROMISE', promise_kept=1, promise_date=past(40))
    insert_intel(conn, aid, commitment='HARD_PROMISE', promise_kept=0, promise_date=past(20))
    pri, has_history = calculate_promise_reliability_index(aid, conn)
    conn.close()
    assert pri == 0.5 and has_history == 1


def test_phase2_features_read_from_db(temp_env):
    conn = get_connection()
    aid = insert_account(conn, tier='HIGH')
    insert_intel(conn, aid, commitment='AVOIDANCE', avoidance=0.85, sentiment='DETERIORATING')
    acct = dict(conn.execute("SELECT * FROM accounts WHERE account_id=?", (aid,)).fetchone())
    vec = build_feature_vector(acct, conn, phase=2)
    conn.close()
    assert vec.shape == (len(PHASE2_FEATURES),)
    assert vec[PHASE2_FEATURES.index('commitment_type_encoded')] == COMMITMENT_TYPE_ORDINAL['AVOIDANCE']
    assert vec[PHASE2_FEATURES.index('contact_avoidance_score')] == 0.85


def test_phase2_features_default_when_no_intel(temp_env):
    conn = get_connection()
    aid = insert_account(conn)
    acct = dict(conn.execute("SELECT * FROM accounts WHERE account_id=?", (aid,)).fetchone())
    vec = build_feature_vector(acct, conn, phase=2)
    conn.close()
    # no transcript → promise reliability imputed to 0.5, has_history 0
    assert vec[PHASE2_FEATURES.index('promise_reliability_index_filled')] == 0.5
    assert vec[PHASE2_FEATURES.index('has_promise_history')] == 0


def test_cold_start_mode_below_threshold(temp_env):
    conn = get_connection()
    aid = insert_account(conn, tier='HIGH')
    pid = insert_prediction(conn, aid, score=0.7, tier='HIGH')
    # a handful of actioned outcomes — well under COLD_START_THRESHOLD (100)
    insert_recommendation(conn, aid, pid, actioned=1, outcome='FULL_PAYMENT')
    assert is_cold_start(conn) is True
    assert count_actioned_outcomes(conn) == 1
    ranked, mode = recommend_treatment(aid, 0.7, 'HIGH', {'commitment_type': 'DEFLECTION'}, conn)
    conn.close()
    assert mode == 'COLD'
    assert ranked and 'action_type' in ranked[0]
