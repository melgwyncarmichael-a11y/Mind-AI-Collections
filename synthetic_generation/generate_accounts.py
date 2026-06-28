import random
import sqlite3
import uuid
from datetime import date, timedelta

import numpy as np

from config.db_config import get_connection, init_database

RISK_DISTRIBUTION = {'LOW': 0.35, 'MEDIUM': 0.30, 'HIGH': 0.25, 'CRITICAL': 0.10}

OUTCOME_WEIGHTS = {
    'LOW':      {'FULL_PAYMENT': 0.85, 'PARTIAL_PAYMENT': 0.10, 'NO_PAYMENT': 0.05},
    'MEDIUM':   {'FULL_PAYMENT': 0.60, 'PARTIAL_PAYMENT': 0.20, 'NO_PAYMENT': 0.20},
    'HIGH':     {'FULL_PAYMENT': 0.35, 'PARTIAL_PAYMENT': 0.20, 'NO_PAYMENT': 0.45},
    'CRITICAL': {'FULL_PAYMENT': 0.10, 'PARTIAL_PAYMENT': 0.15, 'NO_PAYMENT': 0.75},
}

FEATURE_RANGES = {
    'outstanding_balance': {'LOW': (500, 5_000), 'MEDIUM': (2_000, 15_000),
                            'HIGH': (5_000, 30_000), 'CRITICAL': (1_000, 50_000)},
    'days_past_due':       {'LOW': (1, 30), 'MEDIUM': (31, 60),
                            'HIGH': (61, 90), 'CRITICAL': (91, 180)},
    'missed_payments':     {'LOW': (0, 0), 'MEDIUM': (1, 2),
                            'HIGH': (2, 4), 'CRITICAL': (3, 8)},
}

JOB_CATEGORIES = ['MGR', 'OFFICE', 'PROF', 'SALES', 'SELF', 'OTHER']
LOAN_PURPOSES = ['HomeImp', 'DebtCon']


def _generate_account(tier: str) -> dict:
    rng = random.Random()
    np_rng = np.random.default_rng()

    bal_range = FEATURE_RANGES['outstanding_balance'][tier]
    dpd_range = FEATURE_RANGES['days_past_due'][tier]
    mp_range = FEATURE_RANGES['missed_payments'][tier]

    dti_not_disclosed = int(rng.random() < 0.213)
    dti_ratio = None if dti_not_disclosed else round(float(np.clip(np_rng.normal(0.35, 0.15), 0.05, 0.90)), 3)

    prop_value = None if rng.random() < 0.15 else round(rng.uniform(50_000, 500_000), 2)

    return {
        'account_id': f"ACC-{uuid.uuid4().hex[:8].upper()}",
        'outstanding_balance': round(rng.uniform(*bal_range), 2),
        'days_past_due': rng.randint(*dpd_range),
        'dti_ratio': dti_ratio,
        'dti_not_disclosed': dti_not_disclosed,
        'missed_payments': rng.randint(*mp_range),
        'account_age_months': max(1, int(np_rng.normal(180, 72))),
        'credit_lines': max(1, int(np_rng.normal(5, 3))),
        'segment': tier,
        'job_category': rng.choice(JOB_CATEGORIES),
        'loan_purpose': rng.choice(LOAN_PURPOSES),
        'property_value': prop_value,
    }


def generate_accounts(n: int = 500) -> None:
    init_database()
    db = get_connection()

    accounts = []
    for tier, proportion in RISK_DISTRIBUTION.items():
        count = round(n * proportion)
        for _ in range(count):
            accounts.append(_generate_account(tier))

    db.executemany("""
        INSERT OR IGNORE INTO accounts
            (account_id, outstanding_balance, days_past_due, dti_ratio,
             dti_not_disclosed, missed_payments, account_age_months, credit_lines,
             segment, job_category, loan_purpose, property_value)
        VALUES
            (:account_id, :outstanding_balance, :days_past_due, :dti_ratio,
             :dti_not_disclosed, :missed_payments, :account_age_months, :credit_lines,
             :segment, :job_category, :loan_purpose, :property_value)
    """, accounts)
    db.commit()
    print(f"Inserted {len(accounts)} accounts.")
    db.close()


if __name__ == '__main__':
    generate_accounts()
