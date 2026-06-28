"""Tests for the value × propensity channel decision engine."""
import math

import pytest

from layers.layer3_recommendation.channel_strategy import (
    pay_band, value_band, value_at_risk, recommend_channel,
    VALUE_VERY_HIGH,
)


# --- bands -------------------------------------------------------------------
@pytest.mark.parametrize("score,expected", [
    (0.10, 'HIGH'), (0.34, 'HIGH'), (0.35, 'MED'), (0.50, 'MED'),
    (0.64, 'MED'), (0.65, 'LOW'), (0.90, 'LOW'),
])
def test_pay_band_boundaries(score, expected):
    assert pay_band(score) == expected


@pytest.mark.parametrize("bal,expected", [
    (0, 'LOW'), (4999, 'LOW'), (5000, 'MED'), (19999, 'MED'),
    (20000, 'HIGH'), (50000, 'HIGH'),
])
def test_value_band_boundaries(bal, expected):
    assert value_band(bal) == expected


def test_value_at_risk_math():
    assert value_at_risk(10000, 0.3) == 3000.0
    assert value_at_risk(0, 0.9) == 0.0


# --- channel + agent routing -------------------------------------------------
def test_low_value_low_pay_is_leave_out():
    d = recommend_channel(1500, 0.85, 'AVOIDANCE')
    assert d['channel'] == 'NONE'
    assert d['agent'] is None


def test_high_pay_low_value_is_sms():
    d = recommend_channel(2000, 0.15, 'SOFT_INTENT')
    assert d['channel'] == 'SMS'
    assert d['agent'] is None


def test_complex_commitment_routes_to_human():
    for ct in ('HARDSHIP', 'DISPUTE', 'AVOIDANCE'):
        d = recommend_channel(15000, 0.5, ct)   # MED value, MED pay -> VOICE
        assert d['channel'] == 'VOICE'
        assert d['agent'] == 'HUMAN', ct


def test_very_high_value_routes_to_human_even_when_cooperative():
    d = recommend_channel(VALUE_VERY_HIGH, 0.5, 'HARD_PROMISE')
    assert d['channel'] == 'VOICE'
    assert d['agent'] == 'HUMAN'


def test_high_but_not_very_high_value_cooperative_is_bot():
    d = recommend_channel(22000, 0.5, 'HARD_PROMISE')   # >=20k HIGH, <30k
    assert d['channel'] == 'VOICE'
    assert d['agent'] == 'BOT'


# --- robustness --------------------------------------------------------------
def test_nan_commitment_does_not_crash():
    d = recommend_channel(10000, 0.5, float('nan'))
    assert d['channel'] in ('SMS', 'VOICE', 'NONE')
    # NaN must be treated as "no signal", never a complex commitment
    if d['channel'] == 'VOICE':
        assert d['agent'] == 'BOT'


def test_none_commitment_is_handled():
    d = recommend_channel(10000, 0.5, None)
    assert 'strategy' in d and isinstance(d['strategy'], str)


def test_output_contract():
    d = recommend_channel(12000, 0.4, 'DEFLECTION')
    for key in ('channel', 'agent', 'strategy', 'reason', 'value_at_risk',
                'pay_band', 'value_band', 'pay_to_pay_pct'):
        assert key in d
    assert isinstance(d['reason'], str) and d['reason']
