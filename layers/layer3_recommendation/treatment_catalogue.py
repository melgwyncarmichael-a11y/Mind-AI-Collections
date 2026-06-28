TREATMENT_STRATEGIES = {
    'SMS_PAYMENT_LINK': {
        'description': 'Automated SMS with direct payment link',
        'best_for': 'HIGH propensity + HARD_PROMISE or SOFT_INTENT',
        'timing': 'Within 24h of promise',
        'cost': 'LOW',
    },
    'OUTBOUND_CALL': {
        'description': 'Agent-led outbound call',
        'best_for': 'MEDIUM-HIGH propensity + DEFLECTION history',
        'timing': 'Best contact window from predictions table',
        'cost': 'MEDIUM',
    },
    'EMAIL_STATEMENT': {
        'description': 'Formal statement + payment options email',
        'best_for': 'LOW-MEDIUM propensity + DISPUTE objection',
        'timing': 'Business hours',
        'cost': 'LOW',
    },
    'PAYMENT_PLAN_OFFER': {
        'description': 'Structured payment plan proposal',
        'best_for': 'HIGH propensity + HARDSHIP objection',
        'timing': 'Follow up within 48h of hardship disclosure',
        'cost': 'MEDIUM',
    },
    'HARDSHIP_PROGRAMME': {
        'description': 'Formal hardship assessment and programme',
        'best_for': 'CRITICAL tier + HARDSHIP + genuine signals',
        'timing': 'Within 72h',
        'cost': 'HIGH',
    },
    'LEGAL_REFERRAL': {
        'description': 'Refer to legal/external collections',
        'best_for': 'CRITICAL tier + AVOIDANCE + high balance + 90+ DPD',
        'timing': 'End of cycle',
        'cost': 'HIGH',
    },
    'WRITE_OFF_REVIEW': {
        'description': 'Flag for write-off assessment',
        'best_for': 'CRITICAL tier + low balance + exhausted contact attempts',
        'timing': 'End of cycle',
        'cost': 'LOW',
    },
}

# Cold-start rule matrix: (risk_tier, commitment_type) → ordered treatment list
# Used when actioned outcomes < COLD_START_THRESHOLD (before CF has enough signal)
COLD_START_TREATMENT_MATRIX = {
    ('LOW',      'HARD_PROMISE'): ['SMS_PAYMENT_LINK', 'OUTBOUND_CALL', 'EMAIL_STATEMENT'],
    ('LOW',      'SOFT_INTENT'):  ['SMS_PAYMENT_LINK', 'OUTBOUND_CALL', 'EMAIL_STATEMENT'],
    ('LOW',      'DEFLECTION'):   ['OUTBOUND_CALL', 'EMAIL_STATEMENT', 'SMS_PAYMENT_LINK'],
    ('LOW',      'DISPUTE'):      ['EMAIL_STATEMENT', 'OUTBOUND_CALL', 'SMS_PAYMENT_LINK'],
    ('LOW',      'HARDSHIP'):     ['PAYMENT_PLAN_OFFER', 'OUTBOUND_CALL', 'EMAIL_STATEMENT'],
    ('LOW',      'AVOIDANCE'):    ['OUTBOUND_CALL', 'EMAIL_STATEMENT', 'SMS_PAYMENT_LINK'],

    ('MEDIUM',   'HARD_PROMISE'): ['SMS_PAYMENT_LINK', 'OUTBOUND_CALL', 'EMAIL_STATEMENT'],
    ('MEDIUM',   'SOFT_INTENT'):  ['OUTBOUND_CALL', 'SMS_PAYMENT_LINK', 'PAYMENT_PLAN_OFFER'],
    ('MEDIUM',   'DEFLECTION'):   ['OUTBOUND_CALL', 'EMAIL_STATEMENT', 'SMS_PAYMENT_LINK'],
    ('MEDIUM',   'DISPUTE'):      ['EMAIL_STATEMENT', 'OUTBOUND_CALL', 'PAYMENT_PLAN_OFFER'],
    ('MEDIUM',   'HARDSHIP'):     ['PAYMENT_PLAN_OFFER', 'OUTBOUND_CALL', 'EMAIL_STATEMENT'],
    ('MEDIUM',   'AVOIDANCE'):    ['OUTBOUND_CALL', 'EMAIL_STATEMENT', 'SMS_PAYMENT_LINK'],

    ('HIGH',     'HARD_PROMISE'): ['SMS_PAYMENT_LINK', 'OUTBOUND_CALL', 'PAYMENT_PLAN_OFFER'],
    ('HIGH',     'SOFT_INTENT'):  ['OUTBOUND_CALL', 'SMS_PAYMENT_LINK', 'PAYMENT_PLAN_OFFER'],
    ('HIGH',     'DEFLECTION'):   ['OUTBOUND_CALL', 'PAYMENT_PLAN_OFFER', 'SMS_PAYMENT_LINK'],
    ('HIGH',     'DISPUTE'):      ['EMAIL_STATEMENT', 'OUTBOUND_CALL', 'PAYMENT_PLAN_OFFER'],
    ('HIGH',     'HARDSHIP'):     ['PAYMENT_PLAN_OFFER', 'HARDSHIP_PROGRAMME', 'OUTBOUND_CALL'],
    ('HIGH',     'AVOIDANCE'):    ['OUTBOUND_CALL', 'LEGAL_REFERRAL', 'EMAIL_STATEMENT'],

    ('CRITICAL', 'HARD_PROMISE'): ['SMS_PAYMENT_LINK', 'OUTBOUND_CALL', 'PAYMENT_PLAN_OFFER'],
    ('CRITICAL', 'SOFT_INTENT'):  ['OUTBOUND_CALL', 'PAYMENT_PLAN_OFFER', 'SMS_PAYMENT_LINK'],
    ('CRITICAL', 'DEFLECTION'):   ['OUTBOUND_CALL', 'LEGAL_REFERRAL', 'PAYMENT_PLAN_OFFER'],
    ('CRITICAL', 'DISPUTE'):      ['EMAIL_STATEMENT', 'LEGAL_REFERRAL', 'OUTBOUND_CALL'],
    ('CRITICAL', 'HARDSHIP'):     ['HARDSHIP_PROGRAMME', 'PAYMENT_PLAN_OFFER', 'OUTBOUND_CALL'],
    ('CRITICAL', 'AVOIDANCE'):    ['LEGAL_REFERRAL', 'WRITE_OFF_REVIEW', 'OUTBOUND_CALL'],
}

FALLBACK_TREATMENTS = ['OUTBOUND_CALL', 'EMAIL_STATEMENT', 'SMS_PAYMENT_LINK']


def get_cold_start_treatments(risk_tier: str, commitment_type: str) -> list[str]:
    key = (risk_tier, commitment_type)
    return COLD_START_TREATMENT_MATRIX.get(key, FALLBACK_TREATMENTS)
