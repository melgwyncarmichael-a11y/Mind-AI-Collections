import uuid
from datetime import datetime

from config.db_config import get_connection
from config.agent_config import TOKEN_BUDGETS
from layers.layer3_recommendation.collaborative_filter import recommend_treatment
from layers.layer3_recommendation.rationale_generator import generate_rationale, template_rationale
from layers.layer3_recommendation.segmentation import assign_segment

# Only the highest-value accounts get an LLM-written rationale; the rest get a
# deterministic template. An agent only ever works the top of the list, so writing
# 500 LLM rationales/run is wasted spend (and blew the token budget 9x). See CLAUDE.md.
RATIONALE_TOP_N = 20


def strategy_agent(state: dict) -> dict:
    """
    Joins predictions + transcript_intel, runs the recommendation engine, and
    writes a rationale for each top recommendation.

    Rationale is LLM-generated only for the top RATIONALE_TOP_N accounts by Value
    at Risk (balance x propensity); all others get a deterministic template — no
    LLM call. This keeps strategy-phase tokens bounded regardless of book size.
    """
    db = get_connection()
    rec_count = 0

    # Rank today's accounts by Value at Risk and take the top-N for LLM rationale.
    ranked = db.execute("""
        SELECT p.account_id,
               a.outstanding_balance * p.propensity_score AS value_at_risk
        FROM predictions p
        JOIN accounts a ON a.account_id = p.account_id
        WHERE p.prediction_date = date('now')
          AND NOT EXISTS (
              SELECT 1 FROM recommendations r
              WHERE r.account_id = p.account_id
                AND date(r.recommended_at) = date('now')
          )
        ORDER BY value_at_risk DESC
    """).fetchall()

    accounts_needing_strategy = ranked
    top_n_ids = {row['account_id'] for row in ranked[:RATIONALE_TOP_N]}

    for row in accounts_needing_strategy:
        account_id = row['account_id']
        try:
            account = dict(db.execute(
                "SELECT * FROM accounts WHERE account_id = ?", (account_id,)
            ).fetchone())

            prediction = dict(db.execute("""
                SELECT * FROM predictions
                WHERE account_id = ?
                ORDER BY created_at DESC LIMIT 1
            """, (account_id,)).fetchone())

            intel_row = db.execute("""
                SELECT * FROM transcript_intel
                WHERE account_id = ? AND extraction_failed = 0
                ORDER BY extracted_at DESC LIMIT 1
            """, (account_id,)).fetchone()
            intel = dict(intel_row) if intel_row else None

            ranked_treatments, selection_mode = recommend_treatment(
                account_id=account_id,
                propensity_score=prediction['propensity_score'],
                risk_tier=prediction['risk_tier'],
                latest_intel=intel,
                db_conn=db,
            )

            top_action = ranked_treatments[0]['action_type']
            segment = assign_segment(
                account.get('outstanding_balance'),
                prediction.get('propensity_score'),
                (intel or {}).get('commitment_type'),
            )['segment']
            if account_id in top_n_ids:
                rationale = generate_rationale(
                    account=account,
                    prediction=prediction,
                    intel=intel,
                    recommended_action=top_action,
                    segment=segment,
                )
                state['token_usage']['strategy'] = (
                    state['token_usage'].get('strategy', 0)
                    + TOKEN_BUDGETS['rationale_max_tokens']
                )
            else:
                rationale = template_rationale(
                    account=account,
                    prediction=prediction,
                    intel=intel,
                    recommended_action=top_action,
                    segment=segment,
                )

            for rank, treatment in enumerate(ranked_treatments, 1):
                rec_id = f"REC-{uuid.uuid4().hex[:10].upper()}"
                db.execute("""
                    INSERT INTO recommendations
                        (recommendation_id, account_id, prediction_id,
                         action_type, action_rationale, priority_rank,
                         confidence_score, selection_mode)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    rec_id, account_id, prediction['prediction_id'],
                    treatment['action_type'],
                    rationale if rank == 1 else None,
                    rank,
                    treatment['score'],
                    selection_mode,
                ))
            rec_count += 1

        except Exception as e:
            state['errors'].append(f"Strategy error {account_id}: {e}")

    db.commit()
    state['recommendations_ready'] = True
    state['metrics']['recommendations_generated'] = rec_count
    db.close()
    return state
