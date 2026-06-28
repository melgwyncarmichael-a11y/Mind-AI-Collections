"""Tests for the 8-segment portfolio taxonomy."""
import pytest

from layers.layer3_recommendation.segmentation import (
    assign_segment, SEGMENTS, SEGMENT_RULES,
)


@pytest.mark.parametrize("bal,score,ct,expected", [
    (42000, 0.82, 'HARDSHIP',     'Forbearance / Plan'),        # hardship + value
    (1500,  0.85, 'HARDSHIP',     'Write-Off Review'),          # low-value hardship
    (9000,  0.5,  'DISPUTE',      'Dispute Resolution'),
    (15000, 0.78, 'AVOIDANCE',    'Escalation Track'),
    (35000, 0.20, 'HARD_PROMISE', 'Priority Recovery — Human'), # >= 30k
    (22000, 0.50, 'HARD_PROMISE', 'Priority Recovery — Bot'),   # 20k-30k
    (2000,  0.15, 'SOFT_INTENT',  'Self-Cure'),                 # high pay + low value
    (1200,  0.85, 'DEFLECTION',   'Write-Off Review'),          # low value + low pay
    (8000,  0.50, None,           'Watch / Nurture'),           # the middle
])
def test_segment_assignment(bal, score, ct, expected):
    assert assign_segment(bal, score, ct)['segment'] == expected


def test_commitment_takes_precedence_over_value():
    # A high-value account with hardship must be Forbearance, NOT Priority Recovery.
    assert assign_segment(42000, 0.2, 'HARDSHIP')['segment'] == 'Forbearance / Plan'


def test_low_value_avoidance_does_not_escalate():
    # Cheap ghosts are not worth a human escalation.
    seg = assign_segment(1500, 0.85, 'AVOIDANCE')['segment']
    assert seg in ('Write-Off Review', 'Watch / Nurture', 'Self-Cure')
    assert seg != 'Escalation Track'


def test_every_account_gets_a_reason():
    d = assign_segment(12000, 0.4, 'DEFLECTION')
    assert isinstance(d['reason'], str) and len(d['reason']) > 10


def test_nan_commitment_does_not_crash():
    d = assign_segment(10000, 0.5, float('nan'))
    assert d['segment'] in SEGMENTS


def test_every_segment_has_rule_and_posture():
    for seg in SEGMENTS:
        assert seg in SEGMENT_RULES, f"{seg} missing a rule"
        priority, posture = SEGMENTS[seg]
        assert isinstance(priority, int) and posture
