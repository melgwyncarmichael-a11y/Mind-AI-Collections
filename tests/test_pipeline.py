"""Pipeline-path tests: bootstrap, scoring, strategy, reporting, and orchestrator logging.

LLM calls are avoided: ingestion has no unprocessed transcripts, and the strategy agent's
rationale generator is monkeypatched. So these exercise the real DB/ML paths offline.
"""
import agents.strategy_agent as strategy_mod
import agents.reporting_agent as reporting_mod
from config.db_config import get_connection
from layers.layer1_scoring.model_train import bootstrap_first_model
from layers.layer1_scoring.model_predict import load_current_model
from agents.scoring_agent import scoring_agent
from agents.orchestrator import run_pipeline
from tests.conftest import (
    seed_accounts_across_tiers, insert_account, insert_prediction,
    insert_recommendation,
)


def _fresh_state():
    return {'run_date': '2026-06-20', 'intel_complete': False, 'scoring_complete': False,
            'recommendations_ready': False, 'daily_report': '',
            'token_usage': {'ingestion': 0, 'strategy': 0}, 'errors': [], 'metrics': {}}


def test_bootstrap_trains_and_activates_model(temp_env):
    conn = get_connection()
    seed_accounts_across_tiers(conn, per_tier=15)   # 60 accounts, class-balanced
    version_id = bootstrap_first_model(conn)
    active = conn.execute(
        "SELECT version_id, is_active FROM model_versions WHERE is_active=1").fetchone()
    conn.close()
    assert version_id == active['version_id']
    assert (temp_env / "models" / f"{version_id}.pkl").exists()


def test_load_current_model_after_bootstrap(temp_env):
    conn = get_connection()
    seed_accounts_across_tiers(conn, per_tier=15)
    bootstrap_first_model(conn)
    payload = load_current_model(conn)
    conn.close()
    assert payload['phase'] == 1
    assert hasattr(payload['model'], 'predict_proba')


def test_scoring_agent_scores_new_accounts(temp_env):
    conn = get_connection()
    seed_accounts_across_tiers(conn, per_tier=15)
    bootstrap_first_model(conn)            # bootstrap creates today-predictions for the 60
    new_acct = insert_account(conn, tier='HIGH', balance=22000)   # has no prediction yet
    conn.commit()
    conn.close()

    state = scoring_agent(_fresh_state())
    assert state['scoring_complete'] is True

    conn = get_connection()
    pred = conn.execute(
        "SELECT * FROM predictions WHERE account_id=?", (new_acct,)).fetchone()
    conn.close()
    assert pred is not None
    assert 0.0 <= pred['propensity_score'] <= 1.0
    assert pred['risk_tier'] in ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')


def test_strategy_agent_writes_recommendations(temp_env, monkeypatch):
    # No LLM: stub the rationale generator the strategy agent imported.
    monkeypatch.setattr(strategy_mod, 'generate_rationale', lambda **kw: "stub rationale")
    conn = get_connection()
    aid = insert_account(conn, tier='HIGH', balance=20000)
    insert_prediction(conn, aid, score=0.7, tier='HIGH')   # today, no rec yet
    conn.close()

    state = strategy_mod.strategy_agent(_fresh_state())
    assert state['recommendations_ready'] is True

    conn = get_connection()
    recs = conn.execute(
        "SELECT * FROM recommendations WHERE account_id=? AND priority_rank=1", (aid,)).fetchall()
    conn.close()
    assert len(recs) == 1
    assert recs[0]['selection_mode'] in ('COLD', 'WARM')


def test_reporting_agent_writes_file(temp_env):
    conn = get_connection()
    aid = insert_account(conn, tier='HIGH', balance=30000)
    pid = insert_prediction(conn, aid, score=0.8, tier='CRITICAL')
    insert_recommendation(conn, aid, pid, rank=1, actioned=0)
    conn.close()

    state = _fresh_state()
    state['metrics'] = {'accounts_scored': 1, 'transcripts_processed': 0,
                        'recommendations_generated': 1}
    state = reporting_mod.reporting_agent(state)
    assert state['daily_report']
    reports = list((temp_env / "reports").glob("daily_*.txt"))
    assert len(reports) == 1


def test_run_pipeline_logs_a_row(temp_env):
    # Full orchestrator end-to-end, no LLM: no unprocessed transcripts (ingestion 0),
    # accounts already have bootstrap recs today (strategy 0). Exercises wiring + logging.
    conn = get_connection()
    seed_accounts_across_tiers(conn, per_tier=15)
    bootstrap_first_model(conn)
    conn.close()

    result = run_pipeline('2026-06-20')
    assert result['scoring_complete'] is True

    conn = get_connection()
    runs = conn.execute("SELECT * FROM pipeline_runs").fetchall()
    conn.close()
    assert len(runs) == 1
    assert runs[0]['status'] in ('SUCCESS', 'PARTIAL')
    assert runs[0]['token_total'] is not None
