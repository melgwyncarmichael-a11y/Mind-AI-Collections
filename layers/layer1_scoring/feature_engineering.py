import sqlite3
import numpy as np
from typing import Optional

from config.model_config import (
    JOB_CATEGORIES, LOAN_PURPOSES,
    COMMITMENT_TYPE_ORDINAL, SENTIMENT_TRAJECTORY_ORDINAL,
    PHASE1_FEATURES, PHASE2_FEATURES,
)


def build_feature_vector(account: dict, db_conn: sqlite3.Connection, phase: int = 1) -> np.ndarray:
    """Build feature vector for a single account. phase=1 structural only, phase=2 adds transcript."""
    features = {}

    features['dti_ratio'] = account['dti_ratio'] if account['dti_ratio'] is not None else 0.35
    features['dti_not_disclosed'] = int(account['dti_not_disclosed'] or 0)
    features['days_past_due'] = account['days_past_due'] or 0
    features['missed_payments'] = account['missed_payments'] or 0
    features['account_age_months'] = account['account_age_months'] or 180
    features['credit_lines'] = account['credit_lines'] or 5
    features['outstanding_balance'] = account['outstanding_balance'] or 0
    features['property_value_missing'] = int(account['property_value'] is None)

    job = account.get('job_category', 'OTHER')
    features['job_category_encoded'] = JOB_CATEGORIES.index(job) if job in JOB_CATEGORIES else len(JOB_CATEGORIES) - 1

    purpose = account.get('loan_purpose', 'OTHER')
    features['loan_purpose_encoded'] = LOAN_PURPOSES.index(purpose) if purpose in LOAN_PURPOSES else len(LOAN_PURPOSES) - 1

    if phase == 2:
        features.update(_get_transcript_features(account['account_id'], db_conn))

    feature_names = PHASE1_FEATURES if phase == 1 else PHASE2_FEATURES
    return np.array([features.get(f, 0.0) for f in feature_names], dtype=float)


def _get_transcript_features(account_id: str, db_conn: sqlite3.Connection) -> dict:
    row = db_conn.execute("""
        SELECT contact_avoidance_score, promise_reliability_index, has_promise_history,
               sentiment_trajectory, commitment_type, promise_date
        FROM transcript_intel
        WHERE account_id = ?
          AND extraction_failed = 0
        ORDER BY extracted_at DESC
        LIMIT 1
    """, (account_id,)).fetchone()

    if not row:
        return {
            'contact_avoidance_score': 0.0,
            'promise_reliability_index_filled': 0.5,
            'has_promise_history': 0,
            'sentiment_trajectory_encoded': 0,
            'commitment_type_encoded': 1,
            'consecutive_no_contacts': 0,
            'days_since_last_promise': 999,
        }

    pri = row['promise_reliability_index']
    pri_filled = pri if pri is not None else 0.5

    trajectory = row['sentiment_trajectory'] or 'STABLE'
    commitment = row['commitment_type'] or 'DEFLECTION'

    consecutive_no_contacts = _count_consecutive_no_contacts(account_id, db_conn)
    days_since_promise = _days_since_last_promise(row['promise_date'])

    return {
        'contact_avoidance_score': row['contact_avoidance_score'] or 0.0,
        'promise_reliability_index_filled': pri_filled,
        'has_promise_history': row['has_promise_history'] or 0,
        'sentiment_trajectory_encoded': SENTIMENT_TRAJECTORY_ORDINAL.get(trajectory, 0),
        'commitment_type_encoded': COMMITMENT_TYPE_ORDINAL.get(commitment, 1),
        'consecutive_no_contacts': consecutive_no_contacts,
        'days_since_last_promise': days_since_promise,
    }


def _count_consecutive_no_contacts(account_id: str, db_conn: sqlite3.Connection) -> int:
    rows = db_conn.execute("""
        SELECT contact_outcome
        FROM interactions
        WHERE account_id = ?
        ORDER BY contact_date DESC
        LIMIT 10
    """, (account_id,)).fetchall()

    count = 0
    for row in rows:
        if row['contact_outcome'] in ('NO_ANSWER', 'VOICEMAIL'):
            count += 1
        else:
            break
    return count


def _days_since_last_promise(promise_date_str: Optional[str]) -> int:
    if not promise_date_str:
        return 999
    from datetime import date
    try:
        promised = date.fromisoformat(promise_date_str)
        return max(0, (date.today() - promised).days)
    except ValueError:
        return 999
