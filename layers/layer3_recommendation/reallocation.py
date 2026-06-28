"""
Reallocation engine for the human-in-the-loop gate (used by the dashboard).

Learns each segment's human-vs-bot uplift from outcomes and proposes how to spend a
fixed human-call budget, optimising recovery per human-hour, subject to manager
floors/caps. The loop estimates Δ_s per segment, reserves a value-INDEPENDENT
exploration quota each round (so high-uplift/low-value segments still get learned),
then exploits by estimated marginal £ per call (Δ̂_s × balance).

This module is also the home of the AUTHORED synthetic effect model the simulation
runs on. HONESTY (CLAUDE.md realism principle): ACTION_EFFECT is authored by us, not
learned — so the gate demonstrates the governance mechanism on synthetic outcomes,
not real-world recovery. The `experiments/` scripts import from here (correct
dependency direction: experiments → layers, not the reverse).
"""

import numpy as np
import pandas as pd

from config.db_config import get_connection
from synthetic_generation.generate_accounts import OUTCOME_WEIGHTS
from layers.layer3_recommendation.channel_strategy import recommend_channel
from layers.layer3_recommendation.segmentation import assign_segment, SEGMENTS

# --- AUTHORED synthetic effect model (NOT learned from data) -----------------
# pp shift on pay-probability per (segment, action). A human call earns its keep on the
# high-touch segments; SMS ≈ a call on Self-Cure; nothing moves Write-Off; the wrong
# channel (e.g. SMS-ing a dispute) can mildly hurt.
ACTION_EFFECT = {
    'Priority Recovery — Human': {'HUMAN_CALL': .18, 'BOT_CALL': .08, 'SMS': .03, 'NONE': -.05},
    'Priority Recovery — Bot':   {'HUMAN_CALL': .14, 'BOT_CALL': .12, 'SMS': .04, 'NONE': -.04},
    'Dispute Resolution':        {'HUMAN_CALL': .16, 'BOT_CALL': .04, 'SMS': -.05, 'NONE': -.06},
    'Escalation Track':          {'HUMAN_CALL': .15, 'BOT_CALL': .05, 'SMS': .01, 'NONE': -.08},
    'Forbearance / Plan':        {'HUMAN_CALL': .20, 'BOT_CALL': .05, 'SMS': -.02, 'NONE': -.10},
    'Self-Cure':                 {'HUMAN_CALL': .06, 'BOT_CALL': .05, 'SMS': .05, 'NONE': -.02},
    'Watch / Nurture':           {'HUMAN_CALL': .08, 'BOT_CALL': .06, 'SMS': .04, 'NONE': -.03},
    'Write-Off Review':          {'HUMAN_CALL': .03, 'BOT_CALL': .02, 'SMS': .01, 'NONE': .00},
}
BASELINE_ACTION = 'SMS'      # the "no-targeting" counterfactual: SMS everyone

COMMITMENT_PAY_ADJ = {
    'HARD_PROMISE': .20, 'SOFT_INTENT': .10, 'DEFLECTION': -.10,
    'DISPUTE': -.10, 'HARDSHIP': -.05, 'AVOIDANCE': -.25,
}

# True per-segment human-over-bot uplift (the loop never sees this — it learns it).
TRUE_DELTA = {s: ACTION_EFFECT[s]['HUMAN_CALL'] - ACTION_EFFECT[s]['BOT_CALL'] for s in ACTION_EFFECT}

PRIOR_MEAN, PRIOR_SE = 0.05, 0.15      # wide prior → explore unseen segments
EXPLORE_PER_ROUND = 12                 # calls reserved each round to learn under-observed segments
MIN_OBS = 12                           # human observations before a segment's estimate is trusted


def _clip(p, lo=0.02, hi=0.97):
    return max(lo, min(hi, p))


def _base_pay_prob(tier, commitment, reliability, has_history):
    ct = commitment.upper() if isinstance(commitment, str) else ''
    rel = reliability if isinstance(reliability, (int, float)) and reliability == reliability else None
    p = OUTCOME_WEIGHTS.get(tier, OUTCOME_WEIGHTS['MEDIUM'])['FULL_PAYMENT']
    p += COMMITMENT_PAY_ADJ.get(ct, 0.0)
    if has_history and rel is not None:
        p += (rel - 0.5) * 0.40
    return _clip(p)


def _action_key(d: dict) -> str:
    if d['channel'] == 'NONE':
        return 'NONE'
    if d['channel'] == 'SMS':
        return 'SMS'
    return 'HUMAN_CALL' if d['agent'] == 'HUMAN' else 'BOT_CALL'


def load_candidates() -> pd.DataFrame:
    """Voice-eligible accounts with segment, balance, and (synthetic) human/bot pay-probs."""
    db = get_connection()
    df = pd.read_sql_query("""
        SELECT a.account_id, a.segment AS tier, a.outstanding_balance,
               p.propensity_score, ti.commitment_type,
               ti.promise_reliability_index, ti.has_promise_history
        FROM accounts a
        JOIN (SELECT account_id, MAX(created_at) latest FROM predictions GROUP BY account_id) lp
          ON a.account_id = lp.account_id
        JOIN predictions p ON p.account_id = a.account_id AND p.created_at = lp.latest
        LEFT JOIN transcript_intel ti ON ti.account_id = a.account_id
             AND ti.extraction_failed = 0 AND ti.model_version != 'SYNTHETIC_HISTORY'
             AND ti.extracted_at = (SELECT MAX(extracted_at) FROM transcript_intel t2
                 WHERE t2.account_id = a.account_id AND t2.extraction_failed = 0
                   AND t2.model_version != 'SYNTHETIC_HISTORY')
    """, db)
    db.close()

    rows = []
    for r in df.itertuples():
        d = recommend_channel(r.outstanding_balance, r.propensity_score, r.commitment_type)
        if d['channel'] != 'VOICE':
            continue
        s = assign_segment(r.outstanding_balance, r.propensity_score, r.commitment_type)['segment']
        p0 = _base_pay_prob(r.tier, r.commitment_type, r.promise_reliability_index, r.has_promise_history)
        rows.append({
            'account_id': r.account_id, 'segment': s, 'balance': r.outstanding_balance,
            'p_human': _clip(p0 + ACTION_EFFECT[s]['HUMAN_CALL']),
            'p_bot':   _clip(p0 + ACTION_EFFECT[s]['BOT_CALL']),
        })
    return pd.DataFrame(rows)


class Loop:
    def __init__(self):
        # per-segment Bernoulli accumulators for human and bot arms
        self.nh, self.sh = {}, {}      # n, successes (human)
        self.nb, self.sb = {}, {}      # n, successes (bot)

    def observe(self, seg, arm, success):
        if arm == 'H':
            self.nh[seg] = self.nh.get(seg, 0) + 1
            self.sh[seg] = self.sh.get(seg, 0) + success
        else:
            self.nb[seg] = self.nb.get(seg, 0) + 1
            self.sb[seg] = self.sb.get(seg, 0) + success

    def estimate(self, seg):
        nh, nb = self.nh.get(seg, 0), self.nb.get(seg, 0)
        if nh < 3 or nb < 3:
            return PRIOR_MEAN, PRIOR_SE
        ph, pb = self.sh[seg] / nh, self.sb[seg] / nb
        se = np.sqrt(ph * (1 - ph) / nh + pb * (1 - pb) / nb) + 1e-6
        return ph - pb, max(se, 0.01)

    def sample(self, seg, rng):
        m, se = self.estimate(seg)
        return rng.normal(m, se)


def propose(df, loop, budget, rng, floors=None, caps=None):
    """
    Allocate the human budget in three honest passes:
      1) manager floors (guaranteed minimums),
      2) exploration — value-INDEPENDENT, so high-uplift/low-value segments still get learned,
      3) exploitation — by estimated marginal £ (Δ̂_s × value), honouring caps.
    """
    floors, caps = floors or {}, caps or {}
    segs = list(df['segment'].unique())
    by_seg = {s: df[df['segment'] == s].sort_values('balance', ascending=False)['account_id'].tolist()
              for s in segs}
    chosen, seg_count = set(), {}

    def take(seg, k):
        added = 0
        for aid in by_seg[seg]:
            if added >= k or len(chosen) >= budget:
                break
            if aid in chosen:
                continue
            if seg in caps and seg_count.get(seg, 0) >= caps[seg]:
                continue
            chosen.add(aid)
            seg_count[seg] = seg_count.get(seg, 0) + 1
            added += 1
        return added

    for seg, fl in floors.items():
        take(seg, fl)

    explore_left = min(EXPLORE_PER_ROUND, budget - len(chosen))
    under = sorted([s for s in segs if loop.nh.get(s, 0) < MIN_OBS],
                   key=lambda s: loop.nh.get(s, 0))
    guard = 0
    while explore_left > 0 and under and guard < 500:
        s = under[guard % len(under)]
        if take(s, 1):
            explore_left -= 1
        guard += 1

    scored = []
    for r in df.itertuples():
        if r.account_id in chosen:
            continue
        m, _ = loop.estimate(r.segment)
        scored.append((max(0.0, m) * r.balance, r.account_id, r.segment))
    scored.sort(reverse=True)
    for _score, aid, seg in scored:
        if len(chosen) >= budget:
            break
        if seg in caps and seg_count.get(seg, 0) >= caps[seg]:
            continue
        chosen.add(aid)
        seg_count[seg] = seg_count.get(seg, 0) + 1
    return chosen, seg_count, None


def simulate_round(df, chosen, loop, rng):
    """Draw outcomes under the assigned arm, update the loop, return realised + marginal recovery."""
    realised, marginal = 0.0, 0.0
    for r in df.itertuples():
        human = r.account_id in chosen
        p = r.p_human if human else r.p_bot
        paid = rng.random() < p
        realised += paid * r.balance
        loop.observe(r.segment, 'H' if human else 'B', int(paid))
        if human:
            marginal += (r.p_human - r.p_bot) * r.balance
    return realised, marginal


def train_loop(rounds=20, budget=40, seed=1):
    """Run the loop to convergence and return (candidates_df, trained Loop with estimates)."""
    df = load_candidates()
    rng = np.random.default_rng(seed)
    loop = Loop()
    for _ in range(rounds):
        chosen, _c, _u = propose(df, loop, budget, rng)
        simulate_round(df, chosen, loop, rng)
    return df, loop


def projected_per_call(df, loop, chosen, budget):
    """Projected £ per human-call using the loop's LEARNED estimates (what it believes)."""
    tot = 0.0
    for r in df.itertuples():
        if r.account_id in chosen:
            m, _ = loop.estimate(r.segment)
            tot += max(0.0, m) * r.balance
    return tot / budget if budget else 0.0
