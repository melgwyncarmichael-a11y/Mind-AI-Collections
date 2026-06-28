"""Tests for rationale generation — template path and LLM fallback."""
import layers.layer3_recommendation.rationale_generator as rg
from layers.layer3_recommendation.rationale_generator import (
    template_rationale, generate_rationale,
)

ACCOUNT = {'days_past_due': 88, 'outstanding_balance': 35000}
PRED = {'risk_tier': 'CRITICAL', 'propensity_score': 0.82}
INTEL = {'commitment_type': 'HARDSHIP', 'sentiment_trajectory': 'DETERIORATING',
         'contact_avoidance_score': 0.2}


def test_template_is_deterministic_string():
    out = template_rationale(ACCOUNT, PRED, INTEL, 'Human call', 'Forbearance / Plan')
    assert isinstance(out, str) and out
    assert 'Forbearance / Plan' in out


def test_template_without_segment_still_works():
    out = template_rationale(ACCOUNT, PRED, INTEL, 'Human call')
    assert isinstance(out, str) and out


def test_generate_rationale_falls_back_on_api_failure(monkeypatch):
    # Force the LLM call to raise — must return the template, never propagate.
    def boom(**kwargs):
        raise RuntimeError("api down")
    monkeypatch.setattr(rg, 'complete', boom)
    out = generate_rationale(ACCOUNT, PRED, INTEL, 'Human call', 'Forbearance / Plan')
    assert isinstance(out, str) and out
    assert 'Forbearance / Plan' in out


def test_generate_rationale_uses_llm_when_available(monkeypatch):
    monkeypatch.setattr(rg, 'complete', lambda **kw: "MOCKED RATIONALE")
    out = generate_rationale(ACCOUNT, PRED, INTEL, 'Human call', 'Forbearance / Plan')
    assert out == "MOCKED RATIONALE"


def test_handles_missing_intel():
    out = template_rationale(ACCOUNT, PRED, None, 'SMS reminder', 'Self-Cure')
    assert isinstance(out, str) and out
