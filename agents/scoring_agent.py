import uuid
from datetime import date

from config.db_config import get_connection
from config.model_config import PHASE1_FEATURES, PHASE2_FEATURES
from layers.layer1_scoring.feature_engineering import build_feature_vector
from layers.layer1_scoring.model_predict import (
    load_current_model,
    predict_propensity,
    classify_tier,
    extract_decision_path,
    predict_contact_window,
)


def scoring_agent(state: dict) -> dict:
    """
    Loads active model, scores accounts due for rescoring, writes predictions.
    No LLM calls — pure ML. Token usage remains 0 for this agent.
    """
    db = get_connection()

    try:
        payload = load_current_model(db)
    except RuntimeError as e:
        state['errors'].append(f"Scoring agent: {e}")
        state['scoring_complete'] = False
        db.close()
        return state

    model = payload['model']
    phase = payload['phase']
    version_id = payload['version_id']
    feature_names = PHASE1_FEATURES if phase == 1 else PHASE2_FEATURES

    accounts_due = db.execute("""
        SELECT a.*
        FROM accounts a
        WHERE NOT EXISTS (
            SELECT 1 FROM predictions p
            WHERE p.account_id = a.account_id
              AND p.prediction_date = date('now')
        )
        OR EXISTS (
            SELECT 1 FROM transcript_intel ti
            WHERE ti.account_id = a.account_id
              AND ti.extracted_at > (
                  SELECT MAX(p2.created_at) FROM predictions p2
                  WHERE p2.account_id = a.account_id
              )
        )
    """).fetchall()

    scored_count = 0
    tier_changes = []

    for account in accounts_due:
        acc = dict(account)
        try:
            features = build_feature_vector(acc, db, phase=phase)
            score = predict_propensity(model, features)
            tier = classify_tier(score)
            key_drivers = extract_decision_path(model, features, feature_names)
            channel, win_start, win_end = predict_contact_window(acc, db)

            prev_tier = db.execute(
                "SELECT risk_tier FROM predictions WHERE account_id = ? ORDER BY created_at DESC LIMIT 1",
                (acc['account_id'],)
            ).fetchone()

            prediction_id = f"PRD-{uuid.uuid4().hex[:10].upper()}"
            db.execute("""
                INSERT INTO predictions
                    (prediction_id, account_id, propensity_score, risk_tier,
                     best_channel, best_window_start, best_window_end,
                     key_drivers, model_version, prediction_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                prediction_id, acc['account_id'], round(score, 4), tier,
                channel, win_start, win_end,
                key_drivers, version_id, date.today().isoformat(),
            ))

            if prev_tier and prev_tier['risk_tier'] != tier:
                tier_changes.append((acc['account_id'], prev_tier['risk_tier'], tier))

            scored_count += 1

        except Exception as e:
            state['errors'].append(f"Scoring error {acc['account_id']}: {e}")

    db.commit()

    # Bound table growth: drop predictions that are neither the latest for their account
    # nor referenced by a recommendation. FK-safe — referenced rows (incl. the training
    # history paired with actioned recommendations) are always kept.
    pruned = db.execute("""
        DELETE FROM predictions
        WHERE prediction_id NOT IN (
                SELECT prediction_id FROM recommendations WHERE prediction_id IS NOT NULL)
          AND created_at < (
                SELECT MAX(p2.created_at) FROM predictions p2
                WHERE p2.account_id = predictions.account_id)
    """).rowcount
    db.commit()

    state['scoring_complete'] = True
    state['metrics']['accounts_scored'] = scored_count
    state['metrics']['predictions_pruned'] = pruned
    state['metrics']['tier_changes'] = tier_changes
    db.close()
    return state
