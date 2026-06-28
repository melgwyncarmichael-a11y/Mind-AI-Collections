import os
from pathlib import Path

MODEL_DIR = Path(__file__).parent.parent / "data" / "models"

# Hyperparameters inherited from Project 1 credit model, recalibrated for 400-record training set
DECISION_TREE_CONFIG = {
    'max_depth': 5,
    'min_samples_leaf': 10,     # reduced from 18 (calibrated for ~400 training records vs ~4800 originally)
    'class_weight': {0: 1, 1: 3},
    'criterion': 'gini',
    'random_state': 42,
}

RETRAINING_CONFIG = {
    'schedule': 'weekly',
    'minimum_new_records': 50,
    'holdout_split': 0.2,
    'versioning': True,
    'rollback_threshold': 0.05,     # rollback if catch_rate drops >5pp vs best historical
    'log_to_table': 'model_versions',
}

# Phase 1: structural features only (replicates ~76% baseline)
PHASE1_FEATURES = [
    'dti_ratio',
    'dti_not_disclosed',
    'days_past_due',
    'missed_payments',
    'account_age_months',
    'credit_lines',
    'outstanding_balance',
    'property_value_missing',   # binary flag: 1 if property_value is NULL
    'job_category_encoded',
    'loan_purpose_encoded',
]

# Phase 2: Phase 1 + transcript behavioural signals (hypothesis test)
PHASE2_FEATURES = PHASE1_FEATURES + [
    'contact_avoidance_score',
    'promise_reliability_index_filled',  # 0.5 imputed only when has_promise_history=0
    'has_promise_history',
    'sentiment_trajectory_encoded',      # -1=deteriorating, 0=stable/volatile, 1=improving
    'commitment_type_encoded',           # 0=avoidance ... 4=hard_promise
    'consecutive_no_contacts',
    'days_since_last_promise',
]

JOB_CATEGORIES = ['MGR', 'OFFICE', 'PROF', 'SALES', 'SELF', 'OTHER']
LOAN_PURPOSES = ['HomeImp', 'DebtCon', 'OTHER']

COMMITMENT_TYPE_ORDINAL = {
    'AVOIDANCE':    0,
    'DEFLECTION':   1,
    'DISPUTE':      2,
    'HARDSHIP':     3,
    'SOFT_INTENT':  3,
    'HARD_PROMISE': 4,
}

SENTIMENT_TRAJECTORY_ORDINAL = {
    'DETERIORATING': -1,
    'VOLATILE':       0,
    'STABLE':         0,
    'IMPROVING':      1,
}
