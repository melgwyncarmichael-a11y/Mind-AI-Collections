import os
from datetime import date
from pathlib import Path

from config.db_config import get_connection

REPORTS_DIR = Path(__file__).parent.parent / "reports"


def reporting_agent(state: dict) -> dict:
    """
    Generates daily prioritised worklist. Pure SQL — no LLM calls.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    db = get_connection()

    worklist = db.execute("""
        SELECT
            a.account_id,
            a.outstanding_balance,
            a.days_past_due,
            a.segment,
            p.propensity_score,
            p.risk_tier,
            p.best_channel,
            p.best_window_start,
            p.best_window_end,
            p.key_drivers,
            r.action_type,
            r.action_rationale,
            r.confidence_score,
            r.selection_mode,
            ti.commitment_type,
            ti.sentiment_trajectory,
            ti.contact_avoidance_score,
            ti.promise_reliability_index,
            ti.has_promise_history
        FROM recommendations r
        JOIN predictions p ON r.prediction_id = p.prediction_id
        JOIN accounts a ON r.account_id = a.account_id
        LEFT JOIN transcript_intel ti ON r.account_id = ti.account_id
            AND ti.extracted_at = (
                SELECT MAX(ti2.extracted_at)
                FROM transcript_intel ti2
                WHERE ti2.account_id = r.account_id
            )
        WHERE r.priority_rank = 1
          AND r.actioned = 0
          AND date(r.recommended_at) = date('now')
        ORDER BY p.propensity_score DESC, a.days_past_due DESC
        LIMIT 20
    """).fetchall()

    db.close()

    report_path = REPORTS_DIR / f"daily_{date.today().isoformat()}.txt"
    report = _format_worklist([dict(r) for r in worklist], state)

    report_path.write_text(report)
    state['daily_report'] = report
    return state


def _format_worklist(worklist: list[dict], state: dict) -> str:
    today = date.today().isoformat()
    mode_counts = {}
    for row in worklist:
        m = row.get('selection_mode', 'COLD')
        mode_counts[m] = mode_counts.get(m, 0) + 1

    lines = [
        f"MIND AI COLLECTIONS — DAILY WORKLIST {today}",
        f"{'=' * 60}",
        f"Accounts scored: {state['metrics'].get('accounts_scored', 0)}",
        f"Transcripts processed: {state['metrics'].get('transcripts_processed', 0)}",
        f"Recommendations generated: {state['metrics'].get('recommendations_generated', 0)}",
        f"Strategy mode: {mode_counts}",
        f"Errors: {len(state['errors'])}",
        f"{'=' * 60}",
        f"TOP {len(worklist)} PRIORITY ACCOUNTS",
        "",
    ]

    for i, row in enumerate(worklist, 1):
        avoidance = row.get('contact_avoidance_score')
        avoidance_str = f"{avoidance:.2f}" if avoidance is not None else "N/A"
        pri = row.get('promise_reliability_index')
        pri_str = f"{pri:.0%}" if pri is not None else "No history"

        lines += [
            f"#{i} {row['account_id']} | {row['risk_tier']} | Score: {row['propensity_score']:.3f}",
            f"   Balance: £{row['outstanding_balance']:,.0f} | DPD: {row['days_past_due']}",
            f"   Action: {row['action_type']} via {row['best_channel']} "
            f"({row['best_window_start']}:00–{row['best_window_end']}:00)",
            f"   Commitment: {row.get('commitment_type', 'N/A')} | "
            f"Sentiment: {row.get('sentiment_trajectory', 'N/A')} | "
            f"Avoidance: {avoidance_str} | Promise kept: {pri_str}",
        ]

        if row.get('action_rationale'):
            lines.append(f"   Rationale: {row['action_rationale']}")
        lines.append("")

    if state['errors']:
        lines += [f"{'=' * 60}", "ERRORS THIS RUN:"]
        lines += [f"  {e}" for e in state['errors']]

    return "\n".join(lines)
