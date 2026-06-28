"""
Channel & strategy decision engine — the strategic presentation layer.

Turns two numbers (debt value + propensity to pay) plus the transcript
commitment signal into a single, agent-ready instruction:

    WHAT channel   (SMS / VOICE / LEAVE OUT)
    WHO delivers it (BOT / HUMAN  — only for VOICE)
    WHICH strategy  (confirm promise / payment plan / resolve dispute / escalate …)

Decision flow
-------------
Stage 1  INTENSITY   value-band × pay-band  → SMS / VOICE / NONE      (INTENSITY_GRID)
Stage 2  AGENT       VOICE + complex signal → HUMAN, else BOT          (HUMAN_COMMITMENTS)
Stage 3  STRATEGY    commitment_type        → specific play

Human agents are the scarce resource: a call escalates to a human ONLY when the
transcript shows HARDSHIP, DISPUTE, or AVOIDANCE — the cases a bot can't handle.
Everything else stays automated (SMS or bot voice call).

Ranking is by Value at Risk = outstanding_balance × propensity_score
(propensity_score = P(no payment in 30 days)), computed in value_at_risk().
"""

from typing import Optional

# --- thresholds (defaults — safe to tune) -----------------------------------
# propensity_score = P(won't pay). HIGH pay-propensity = LOW score.
PAY_BAND_HIGH_MAX = 0.35      # score < 0.35  → likely to pay
PAY_BAND_MED_MAX = 0.65       # 0.35–0.65     → persuadable ; ≥0.65 → unlikely

VALUE_BAND_LOW_MAX = 5_000    # < £5k          → low value
VALUE_BAND_MED_MAX = 20_000   # £5k–£20k       → medium ; ≥£20k → high value
VALUE_VERY_HIGH = 30_000      # within HIGH: ≥ this earns a human collector (stakes justify effort)

# Transcript signals that require a human (bot can't negotiate / resolve / persuade).
HUMAN_COMMITMENTS = {'HARDSHIP', 'DISPUTE', 'AVOIDANCE'}

# Stage 1 — intensity by (pay_band, value_band)
INTENSITY_GRID = {
    ('HIGH', 'LOW'):  'SMS',
    ('HIGH', 'MED'):  'SMS',
    ('HIGH', 'HIGH'): 'VOICE',
    ('MED',  'LOW'):  'SMS',
    ('MED',  'MED'):  'VOICE',
    ('MED',  'HIGH'): 'VOICE',
    ('LOW',  'LOW'):  'NONE',
    ('LOW',  'MED'):  'SMS',
    ('LOW',  'HIGH'): 'VOICE',
}


def value_at_risk(outstanding_balance: float, propensity_score: float) -> float:
    """Expected £ lost if no action is taken. The ranking key."""
    return round((outstanding_balance or 0.0) * (propensity_score or 0.0), 2)


def pay_band(propensity_score: float) -> str:
    """HIGH / MED / LOW propensity to PAY (inverse of the won't-pay score)."""
    s = propensity_score or 0.0
    if s < PAY_BAND_HIGH_MAX:
        return 'HIGH'
    if s < PAY_BAND_MED_MAX:
        return 'MED'
    return 'LOW'


def value_band(outstanding_balance: float) -> str:
    v = outstanding_balance or 0.0
    if v < VALUE_BAND_LOW_MAX:
        return 'LOW'
    if v < VALUE_BAND_MED_MAX:
        return 'MED'
    return 'HIGH'


def _norm_commitment(commitment_type) -> Optional[str]:
    """
    Normalise a commitment_type to an upper-case string or None.
    Guards against pandas passing NaN (a float, and truthy!) for missing transcripts.
    """
    if not isinstance(commitment_type, str):
        return None
    return commitment_type.upper()


def _strategy(intensity: str, agent: Optional[str], commitment_type: Optional[str]) -> tuple[str, str]:
    """Returns (strategy_label, reason) — Stage 3 refinement by transcript signal."""
    ct = _norm_commitment(commitment_type) or 'UNKNOWN'

    if intensity == 'NONE':
        return ('Leave out — write-off review',
                'Low value and low likelihood of payment; effort not justified.')

    if intensity == 'SMS':
        if ct == 'HARD_PROMISE':
            return ('SMS payment link — confirm promise',
                    'Likely to pay and committed; a self-serve link is enough.')
        if ct == 'DISPUTE':
            return ('SMS statement link',
                    'Send balance detail; no human needed at this value/risk.')
        return ('SMS payment reminder',
                'Automated nudge fits the value and pay-propensity.')

    # intensity == 'VOICE'
    if agent == 'HUMAN':
        if ct == 'HARDSHIP':
            return ('Human call — negotiate payment plan / hardship',
                    'Genuine hardship disclosed; needs human empathy and a tailored plan.')
        if ct == 'DISPUTE':
            return ('Human call — resolve dispute',
                    'Debt is being challenged; a human must resolve before payment.')
        if ct == 'AVOIDANCE':
            return ('Human call — firm contact / escalate',
                    'Active avoidance; needs a human to break through or escalate.')
        return ('Human call — secure high-value account',
                'High balance at stake; assign a human collector to secure payment.')

    # agent == 'BOT'
    if ct == 'HARD_PROMISE':
        return ('Bot call — confirm promise + send link',
                'High value and committed; bot can confirm and secure payment.')
    if ct == 'SOFT_INTENT':
        return ('Bot call — nudge to firm commitment',
                'Willing but vague; bot prompts a concrete date/amount.')
    if ct == 'DEFLECTION':
        return ('Bot call — structured follow-up',
                'Stalling pattern; bot runs a scripted follow-up.')
    return ('Bot call',
            'Value justifies a call; situation is routine enough for the bot.')


def recommend_channel(
    outstanding_balance: float,
    propensity_score: float,
    commitment_type: Optional[str] = None,
) -> dict:
    """
    The single decision. Returns everything the Action Board needs to render one row.

    channel: 'SMS' | 'VOICE' | 'NONE'
    agent:   'BOT' | 'HUMAN' | None   (None unless channel is VOICE)
    """
    ct = _norm_commitment(commitment_type)
    var = value_at_risk(outstanding_balance, propensity_score)
    pb = pay_band(propensity_score)
    vb = value_band(outstanding_balance)
    intensity = INTENSITY_GRID[(pb, vb)]

    if intensity == 'VOICE':
        # Human when the call is complex (hardship/dispute/avoidance) OR the balance is
        # large enough that securing it personally is worth a human collector.
        very_high = (outstanding_balance or 0) >= VALUE_VERY_HIGH
        agent = 'HUMAN' if (ct in HUMAN_COMMITMENTS or very_high) else 'BOT'
    else:
        agent = None

    strategy, reason = _strategy(intensity, agent, ct)

    return {
        'channel': intensity,            # SMS / VOICE / NONE
        'agent': agent,                  # BOT / HUMAN / None
        'strategy': strategy,
        'reason': reason,
        'value_at_risk': var,
        'pay_band': pb,
        'value_band': vb,
        'pay_to_pay_pct': round((1.0 - (propensity_score or 0.0)) * 100),
    }
