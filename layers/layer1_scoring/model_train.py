import pickle
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, precision_score

from config.model_config import DECISION_TREE_CONFIG, RETRAINING_CONFIG, MODEL_DIR, PHASE1_FEATURES
from layers.layer1_scoring.feature_engineering import build_feature_vector


def train_model(
    db_conn: sqlite3.Connection,
    phase: int = 1,
    notes: str = '',
) -> str:
    """
    Train Decision Tree on all accounts with known 30-day outcomes.
    Returns version_id. Saves model file and inserts row into model_versions.
    """
    rows = db_conn.execute("""
        SELECT a.*, r.outcome
        FROM accounts a
        JOIN recommendations r ON a.account_id = r.account_id
        WHERE r.outcome IS NOT NULL
          AND r.actioned = 1
    """).fetchall()

    if len(rows) < RETRAINING_CONFIG['minimum_new_records']:
        raise ValueError(f"Only {len(rows)} records — minimum is {RETRAINING_CONFIG['minimum_new_records']}")

    X = np.array([build_feature_vector(dict(r), db_conn, phase=phase) for r in rows])
    y = np.array([1 if r['outcome'] in ('NO_PAYMENT', 'PROMISE_BROKEN') else 0 for r in rows])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=RETRAINING_CONFIG['holdout_split'],
        random_state=42,
        stratify=y,
    )

    model = DecisionTreeClassifier(**DECISION_TREE_CONFIG)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    catch_rate = recall_score(y_test, y_pred, zero_division=0)
    false_alarm_rate = 1 - precision_score(y_test, y_pred, zero_division=0)

    version_id = f"MDL-{uuid.uuid4().hex[:8].upper()}"
    model_path = MODEL_DIR / f"{version_id}.pkl"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with open(model_path, 'wb') as f:
        pickle.dump({'model': model, 'phase': phase, 'version_id': version_id}, f)

    _maybe_rollback(db_conn, catch_rate)

    db_conn.execute("""
        UPDATE model_versions SET is_active = 0
    """)
    db_conn.execute("""
        INSERT INTO model_versions
            (version_id, model_type, trained_at, training_records,
             catch_rate, false_alarm_rate, transcript_features_included,
             model_path, is_active, notes)
        VALUES (?, 'PROPENSITY', ?, ?, ?, ?, ?, ?, 1, ?)
    """, (
        version_id, datetime.now().isoformat(), len(rows),
        catch_rate, false_alarm_rate,
        int(phase == 2), str(model_path), notes,
    ))
    db_conn.commit()

    return version_id


def bootstrap_first_model(db_conn: sqlite3.Connection) -> str:
    """
    First-run initialisation: generate synthetic outcomes for accounts,
    train Phase 1 model, seed model_versions so the pipeline can start.
    Called once before the pipeline runs for the first time.
    """
    import random
    from config.synthetic_generation import OUTCOME_WEIGHTS  # generated in week 1

    accounts = db_conn.execute("SELECT * FROM accounts").fetchall()
    if not accounts:
        raise RuntimeError("No accounts found — run generate_accounts.py first")

    existing_model = db_conn.execute("SELECT COUNT(*) AS n FROM model_versions").fetchone()
    if existing_model['n'] > 0:
        return db_conn.execute(
            "SELECT version_id FROM model_versions WHERE is_active = 1"
        ).fetchone()['version_id']

    for account in accounts:
        tier = account['segment']
        weights = OUTCOME_WEIGHTS.get(tier, OUTCOME_WEIGHTS['MEDIUM'])
        outcome = random.choices(
            list(weights.keys()),
            weights=list(weights.values()),
        )[0]

        rec_id = f"REC-BOOT-{account['account_id']}"
        pred_id = f"PRD-BOOT-{account['account_id']}"
        db_conn.execute("""
            INSERT OR IGNORE INTO predictions
                (prediction_id, account_id, propensity_score, risk_tier,
                 best_channel, best_window_start, best_window_end,
                 key_drivers, model_version, prediction_date)
            VALUES (?, ?, 0.5, ?, 'OUTBOUND_CALL', 9, 17, '{}', 'BOOTSTRAP', date('now'))
        """, (pred_id, account['account_id'], tier))

        db_conn.execute("""
            INSERT OR IGNORE INTO recommendations
                (recommendation_id, account_id, prediction_id, action_type,
                 priority_rank, confidence_score, actioned, outcome, selection_mode)
            VALUES (?, ?, ?, 'OUTBOUND_CALL', 1, 0.5, 1, ?, 'COLD')
        """, (rec_id, account['account_id'], pred_id, outcome))

    db_conn.commit()
    return train_model(db_conn, phase=1, notes='bootstrap — synthetic outcomes')


def _maybe_rollback(db_conn: sqlite3.Connection, new_catch_rate: float) -> None:
    """
    If the new model's catch rate drops >5pp vs the best historical,
    mark the best historical model as active (it will be loaded next run).
    The new model is still saved for audit — we never delete versions.
    """
    best = db_conn.execute("""
        SELECT version_id, catch_rate FROM model_versions
        ORDER BY catch_rate DESC LIMIT 1
    """).fetchone()

    if best and (best['catch_rate'] - new_catch_rate) > RETRAINING_CONFIG['rollback_threshold']:
        db_conn.execute("UPDATE model_versions SET is_active = 0")
        db_conn.execute(
            "UPDATE model_versions SET is_active = 1 WHERE version_id = ?",
            (best['version_id'],)
        )
        db_conn.commit()
