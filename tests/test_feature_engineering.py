"""Tests for Phase 1 feature vector construction (no DB needed for phase 1)."""
import numpy as np

from config.model_config import PHASE1_FEATURES
from layers.layer1_scoring.feature_engineering import build_feature_vector

ACCOUNT = {
    'account_id': 'ACC-TEST',
    'dti_ratio': 0.4, 'dti_not_disclosed': 0,
    'days_past_due': 60, 'missed_payments': 2,
    'account_age_months': 120, 'credit_lines': 4,
    'outstanding_balance': 12000, 'property_value': 80000,
    'job_category': 'PROF', 'loan_purpose': 'DebtCon',
}


def test_phase1_vector_length_and_type():
    v = build_feature_vector(ACCOUNT, None, phase=1)
    assert isinstance(v, np.ndarray)
    assert v.shape == (len(PHASE1_FEATURES),)
    assert v.dtype == float


def test_dti_not_disclosed_is_a_signal_not_imputed():
    # When DTI is missing the flag must be 1 (absence is signal, not a gap).
    acct = dict(ACCOUNT, dti_ratio=None, dti_not_disclosed=1)
    v = build_feature_vector(acct, None, phase=1)
    idx = PHASE1_FEATURES.index('dti_not_disclosed')
    assert v[idx] == 1.0


def test_property_value_missing_flag():
    acct = dict(ACCOUNT, property_value=None)
    v = build_feature_vector(acct, None, phase=1)
    idx = PHASE1_FEATURES.index('property_value_missing')
    assert v[idx] == 1.0


def test_unknown_job_category_does_not_crash():
    acct = dict(ACCOUNT, job_category='NONSENSE')
    v = build_feature_vector(acct, None, phase=1)
    assert v.shape == (len(PHASE1_FEATURES),)
