"""
Portfolio segmentation — assigns each account to a named strategic group.

Where channel_strategy answers "what do we DO with this account today", segmentation
answers "what KIND of account is this" — the operational track a collections manager
thinks in. It reuses the same axes (value band x pay-propensity band) plus the
transcript commitment signal, but outputs a named segment for the portfolio view.

Routing logic (precedence matters — operational tracks first, like a real shop):
    1. HARDSHIP            -> Forbearance / Plan      (affordability-based restructure)
    2. DISPUTE            -> Dispute Resolution       (validate the debt before collecting)
    3. AVOIDANCE + value  -> Escalation Track         (persistent non-engagement worth chasing)
    then, for the cooperative remainder:
    4. high value         -> Priority Recovery        (worth the effort regardless of ease)
    5. high pay + low val -> Self-Cure                (will pay; automate, don't spend effort)
    6. low val + low pay  -> Write-Off Review         (effort not justified)
    7. otherwise          -> Watch / Nurture          (the middle, monitor)
"""

from typing import Optional

from layers.layer3_recommendation.channel_strategy import (
    pay_band, value_band, value_at_risk, _norm_commitment, VALUE_VERY_HIGH,
)

# segment -> short trigger rule (for the dashboard glossary; single source of truth)
SEGMENT_RULES = {
    'Priority Recovery — Human': 'High value ≥ £30k (cooperative/uncomplicated signal)',
    'Priority Recovery — Bot':   'High value £20k–£30k',
    'Dispute Resolution':        'Call shows the debt is being disputed',
    'Escalation Track':          'Persistent avoidance on a medium/high-value balance',
    'Forbearance / Plan':        'Hardship disclosed on a medium/high-value balance',
    'Self-Cure':                 'Likely to pay + low value (< £5k)',
    'Watch / Nurture':           'Mid value / mid propensity — the middle of the book',
    'Write-Off Review':          'Low value + low propensity, or low-value hardship',
}

# segment -> (priority for portfolio ordering, one-line posture)
SEGMENTS = {
    'Priority Recovery — Human': (1, 'Very high value — assign a human collector to secure it personally.'),
    'Priority Recovery — Bot':   (2, 'High value, routine signal — bot voice confirms and secures payment.'),
    'Dispute Resolution':        (2, 'Debt is challenged — resolve validity before pursuing payment.'),
    'Escalation Track':          (3, 'Persistent avoidance on a valuable account — escalate / legal path.'),
    'Forbearance / Plan':        (3, 'Hardship with recoverable value — restructure to an affordable plan.'),
    'Self-Cure':                 (4, 'Likely to pay on a light touch — automate, reserve no human effort.'),
    'Watch / Nurture':           (5, 'Middle of the book — monitor and keep contact warm.'),
    'Write-Off Review':          (6, 'Low value / low likelihood (incl. low-value hardship) — review for write-off.'),
}


def assign_segment(
    outstanding_balance: float,
    propensity_score: float,
    commitment_type: Optional[str] = None,
) -> dict:
    ct = _norm_commitment(commitment_type)
    pb = pay_band(propensity_score)     # HIGH / MED / LOW propensity to PAY
    vb = value_band(outstanding_balance)
    bal = outstanding_balance or 0
    pay_pct = round((1.0 - (propensity_score or 0.0)) * 100)
    b = f"£{bal:,.0f}"

    if ct == 'HARDSHIP':
        # Worth restructuring only if there's recoverable value; low-value hardship
        # is too much effort for too little — review for write-off instead.
        if vb in ('MED', 'HIGH'):
            seg = 'Forbearance / Plan'
            reason = f"Hardship disclosed on a {b} balance — restructure to an affordable plan."
        else:
            seg = 'Write-Off Review'
            reason = f"Hardship but only {b} at stake — too little to justify a plan; review for write-off."
    elif ct == 'DISPUTE':
        seg = 'Dispute Resolution'
        reason = f"Debt is being disputed ({b}) — validate the balance before pursuing payment."
    elif ct == 'AVOIDANCE' and vb in ('MED', 'HIGH'):
        seg = 'Escalation Track'
        reason = f"Persistent avoidance on a {b} balance — escalate / firm contact."
    elif vb == 'HIGH':
        # Split by stakes: the biggest balances get a human collector, the rest a bot.
        if bal >= VALUE_VERY_HIGH:
            seg = 'Priority Recovery — Human'
            reason = f"Very high balance ({b}) — assign a human collector to secure it personally."
        else:
            seg = 'Priority Recovery — Bot'
            reason = f"High balance ({b}) with a routine signal — bot voice can secure it."
    elif pb == 'HIGH' and vb == 'LOW':
        seg = 'Self-Cure'
        reason = f"Likely to pay (~{pay_pct}%) on a small balance ({b}) — automate with SMS."
    elif vb == 'LOW' and pb == 'LOW':
        seg = 'Write-Off Review'
        reason = f"Low balance ({b}) and low likelihood to pay (~{pay_pct}%) — review for write-off."
    else:
        seg = 'Watch / Nurture'
        reason = f"Mid-range value ({b}) and propensity (~{pay_pct}%) — monitor and keep contact warm."

    priority, posture = SEGMENTS[seg]
    return {
        'segment': seg,
        'priority': priority,
        'posture': posture,
        'reason': reason,
        'value_at_risk': value_at_risk(outstanding_balance, propensity_score),
        'pay_band': pb,
        'value_band': vb,
    }
