import json
import pickle
import sqlite3
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from config.model_config import PHASE1_FEATURES, PHASE2_FEATURES, DECISION_TREE_CONFIG


def load_current_model(db_conn: sqlite3.Connection) -> dict:
    """
    Load the active model. Returns dict with keys: model, phase, version_id.
    Rollback logic (in model_train._maybe_rollback) sets is_active correctly,
    so this always loads the right version.
    """
    row = db_conn.execute(
        "SELECT model_path, version_id FROM model_versions WHERE is_active = 1 ORDER BY trained_at DESC LIMIT 1"
    ).fetchone()

    if not row:
        raise RuntimeError("No active model found. Run bootstrap_first_model() first.")

    with open(row['model_path'], 'rb') as f:
        payload = pickle.load(f)

    return payload


def predict_propensity(model: DecisionTreeClassifier, features: np.ndarray) -> float:
    return float(model.predict_proba(features.reshape(1, -1))[0][1])


def classify_tier(score: float) -> str:
    if score < 0.20:
        return 'LOW'
    elif score < 0.40:
        return 'MEDIUM'
    elif score < 0.60:
        return 'HIGH'
    return 'CRITICAL'


def extract_decision_path(
    model: DecisionTreeClassifier,
    features: np.ndarray,
    feature_names: list[str],
) -> str:
    """
    Walk the decision tree path for a single sample.
    Returns JSON string of the top-3 features on the decision path by split depth.
    Stored as TEXT in SQLite (JSONB in Postgres).
    """
    tree = model.tree_
    sample = features.reshape(1, -1)
    node_indicator = model.decision_path(sample)
    node_ids = node_indicator.indices

    drivers = []
    for node_id in node_ids:
        if tree.feature[node_id] < 0:
            continue
        feat_idx = tree.feature[node_id]
        feat_name = feature_names[feat_idx]
        threshold = tree.threshold[node_id]
        value = float(features[feat_idx])
        direction = 'below' if value <= threshold else 'above'
        drivers.append({
            'feature': feat_name,
            'value': round(value, 4),
            'threshold': round(threshold, 4),
            'direction': direction,
        })

    return json.dumps(drivers[:3])


def predict_contact_window(account: dict, db_conn: sqlite3.Connection) -> tuple[str, int, int]:
    """
    Returns (best_channel, window_start_hour, window_end_hour).

    Uses job category and DPD as proxies for contact preference.
    Replace with real contact-time analysis once interaction logs accumulate
    (query interactions by hour of day grouped by contact_outcome='CONNECTED').
    """
    job = (account.get('job_category') or 'OTHER').upper()
    dpd = account.get('days_past_due', 0) or 0

    office_jobs = {'MGR', 'PROF', 'OFFICE'}

    if dpd >= 90:
        channel = 'OUTBOUND_CALL'
        window_start, window_end = 8, 20
    elif job in office_jobs:
        channel = 'OUTBOUND_CALL'
        window_start, window_end = 17, 20
    elif job == 'SELF':
        channel = 'OUTBOUND_CALL'
        window_start, window_end = 10, 14
    else:
        channel = 'SMS_PAYMENT_LINK'
        window_start, window_end = 9, 21

    best_contact = db_conn.execute("""
        SELECT strftime('%H', contact_date) AS hour, COUNT(*) AS n
        FROM interactions
        WHERE account_id = ?
          AND contact_outcome = 'CONNECTED'
        GROUP BY hour
        ORDER BY n DESC
        LIMIT 1
    """, (account['account_id'],)).fetchone()

    if best_contact:
        best_hour = int(best_contact['hour'])
        window_start = max(8, best_hour - 1)
        window_end = min(21, best_hour + 2)

    return channel, window_start, window_end
