import json
import uuid
from datetime import datetime
from typing import TypedDict, List

from langgraph.graph import StateGraph, START, END

from agents.ingestion_agent import ingestion_agent
from agents.scoring_agent import scoring_agent
from agents.strategy_agent import strategy_agent
from agents.reporting_agent import reporting_agent
from config.agent_config import AGENT_SAFETY_CONFIG
from config.db_config import get_connection


class CollectionsState(TypedDict):
    run_date: str
    intel_complete: bool
    scoring_complete: bool
    recommendations_ready: bool
    daily_report: str
    token_usage: dict         # {'ingestion': int, 'strategy': int}
    errors: List[str]
    metrics: dict             # accounts_scored, transcripts_processed, catch_rate snapshot


def build_pipeline() -> object:
    workflow = StateGraph(CollectionsState)

    workflow.add_node("ingestion_agent", ingestion_agent)
    workflow.add_node("scoring_agent", scoring_agent)
    workflow.add_node("strategy_agent", strategy_agent)
    workflow.add_node("reporting_agent", reporting_agent)

    workflow.add_edge(START, "ingestion_agent")
    workflow.add_edge("ingestion_agent", "scoring_agent")
    workflow.add_edge("scoring_agent", "strategy_agent")
    workflow.add_edge("strategy_agent", "reporting_agent")
    workflow.add_edge("reporting_agent", END)

    return workflow.compile()


def run_pipeline(run_date: str) -> CollectionsState:
    app = build_pipeline()
    started_at = datetime.now().isoformat()

    initial_state: CollectionsState = {
        'run_date': run_date,
        'intel_complete': False,
        'scoring_complete': False,
        'recommendations_ready': False,
        'daily_report': '',
        'token_usage': {'ingestion': 0, 'strategy': 0},
        'errors': [],
        'metrics': {},
    }

    result = app.invoke(
        initial_state,
        config={'recursion_limit': AGENT_SAFETY_CONFIG['recursion_limit']},
    )

    token_total = sum(result['token_usage'].values())
    budget = AGENT_SAFETY_CONFIG['token_budget_per_run']
    if token_total > budget:
        result['errors'].append(
            f"Token budget exceeded: {token_total} > {budget}"
        )

    _log_pipeline_run(result, started_at, token_total, budget)
    return result


def _log_pipeline_run(
    state: CollectionsState,
    started_at: str,
    token_total: int,
    token_budget: int,
) -> None:
    """Write run summary to pipeline_runs table for the dashboard."""
    finished_at = datetime.now().isoformat()
    start_dt = datetime.fromisoformat(started_at)
    finish_dt = datetime.fromisoformat(finished_at)
    duration = (finish_dt - start_dt).total_seconds()

    errors = state.get('errors', [])
    status = 'FAILED' if not state.get('scoring_complete') else (
        'PARTIAL' if errors else 'SUCCESS'
    )

    metrics = state.get('metrics', {})

    # Snapshot active model metadata
    db = get_connection()
    model_row = db.execute(
        "SELECT version_id, catch_rate FROM model_versions WHERE is_active = 1 LIMIT 1"
    ).fetchone()
    catch_rate = model_row['catch_rate'] if model_row else None
    model_version = model_row['version_id'] if model_row else None

    # Determine selection mode from today's recommendations
    mode_rows = db.execute("""
        SELECT selection_mode, COUNT(*) AS n
        FROM recommendations
        WHERE date(recommended_at) = date('now')
        GROUP BY selection_mode
    """).fetchall()
    modes = {r['selection_mode']: r['n'] for r in mode_rows}
    if len(modes) > 1:
        selection_mode = 'MIXED'
    elif modes:
        selection_mode = list(modes.keys())[0]
    else:
        selection_mode = 'COLD'

    db.execute("""
        INSERT OR IGNORE INTO pipeline_runs (
            run_id, run_date, started_at, finished_at, duration_seconds,
            status, accounts_scored, transcripts_processed, recommendations_made,
            extraction_failures, selection_mode,
            token_ingestion, token_strategy, token_total, token_budget,
            error_count, errors_json, catch_rate_snapshot, model_version_active
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        f"RUN-{uuid.uuid4().hex[:8].upper()}",
        state.get('run_date'),
        started_at,
        finished_at,
        round(duration, 1),
        status,
        metrics.get('accounts_scored', 0),
        metrics.get('transcripts_processed', 0),
        metrics.get('recommendations_generated', 0),
        metrics.get('extraction_failures', 0),
        selection_mode,
        state['token_usage'].get('ingestion', 0),
        state['token_usage'].get('strategy', 0),
        token_total,
        token_budget,
        len(errors),
        json.dumps(errors),
        catch_rate,
        model_version,
    ))
    db.commit()
    db.close()
