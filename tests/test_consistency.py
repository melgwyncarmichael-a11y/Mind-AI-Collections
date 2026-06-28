"""Cross-module invariants: segment ↔ channel action must agree, and nothing should crash."""
from layers.layer3_recommendation.channel_strategy import recommend_channel
from layers.layer3_recommendation.segmentation import assign_segment, SEGMENTS

COMMITMENTS = [None, 'HARD_PROMISE', 'SOFT_INTENT', 'DEFLECTION',
               'DISPUTE', 'HARDSHIP', 'AVOIDANCE', float('nan')]


def test_priority_human_segment_aligns_with_human_action():
    seg = assign_segment(40000, 0.5, 'HARD_PROMISE')['segment']
    ch = recommend_channel(40000, 0.5, 'HARD_PROMISE')
    assert seg == 'Priority Recovery — Human'
    assert ch['channel'] == 'VOICE' and ch['agent'] == 'HUMAN'


def test_priority_bot_segment_aligns_with_bot_action():
    seg = assign_segment(22000, 0.5, 'HARD_PROMISE')['segment']
    ch = recommend_channel(22000, 0.5, 'HARD_PROMISE')
    assert seg == 'Priority Recovery — Bot'
    assert ch['channel'] == 'VOICE' and ch['agent'] == 'BOT'


def test_self_cure_segment_aligns_with_sms():
    seg = assign_segment(2000, 0.15, 'SOFT_INTENT')['segment']
    ch = recommend_channel(2000, 0.15, 'SOFT_INTENT')
    assert seg == 'Self-Cure'
    assert ch['channel'] == 'SMS'


def test_forbearance_low_value_uses_sms_not_human():
    """
    DELIBERATE (confirmed with the user): 'Forbearance' is a strategic TRACK, not a promise
    of human handling. A low-value hardship account that is likely to pay gets an automated
    SMS plan link — human effort is reserved for high-value accounts (the £30k threshold),
    per the recovery-per-human-hour principle. Segment and action serving different purposes
    here is intended, not a bug. Do not "fix" this to force Forbearance -> human.
    """
    seg = assign_segment(8000, 0.2, 'HARDSHIP')['segment']
    ch = recommend_channel(8000, 0.2, 'HARDSHIP')
    assert seg == 'Forbearance / Plan'
    assert ch['channel'] == 'SMS' and ch['agent'] is None


def test_fuzz_no_crash_valid_outputs():
    """Sweep balance × score × commitment — every output must be well-formed."""
    for bal in (0, 1500, 8000, 22000, 35000, 60000):
        for score in (0.0, 0.15, 0.4, 0.65, 0.85, 1.0):
            for ct in COMMITMENTS:
                ch = recommend_channel(bal, score, ct)
                sg = assign_segment(bal, score, ct)
                assert ch['channel'] in ('SMS', 'VOICE', 'NONE')
                assert ch['agent'] in (None, 'BOT', 'HUMAN')
                # agent is set iff it's a voice call
                assert (ch['agent'] is None) == (ch['channel'] != 'VOICE')
                assert sg['segment'] in SEGMENTS
                assert isinstance(sg['reason'], str) and sg['reason']
