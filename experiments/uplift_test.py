"""
Per-segment treatment-uplift test.

Question: does acting on the tool's recommendation improve recovery — and where?
Uplift is measured against a "no-targeting" baseline (blanket SMS to everyone), so it
answers: how much does giving the RIGHT channel to the RIGHT segment beat doing the
cheap default everywhere?

HONESTY (see CLAUDE.md realism principle): the action-effectiveness numbers below are
AUTHORED by us, not learned from data. So this test shows whether the system can
RECOVER a planted per-segment effect at our sample sizes — not the real-world uplift.
The baseline (blanket SMS) and the effect sizes are assumptions, printed in full.

Method:
  base pay-prob p0   = tier full-pay rate, shifted by commitment + promise reliability
  p_recommended      = clip(p0 + effect[segment][recommended_action])
  p_baseline         = clip(p0 + effect[segment][SMS])
  uplift             = pay-rate(recommended) − pay-rate(baseline)
Outcomes are drawn paired (same random draw per account) and Monte-Carlo'd for a CI.

Usage:
    python -m experiments.uplift_test
"""

import numpy as np
import pandas as pd

from config.db_config import get_connection
from layers.layer3_recommendation.channel_strategy import recommend_channel
from layers.layer3_recommendation.segmentation import assign_segment, SEGMENTS
# The authored synthetic effect model + helpers now live in the engine module
# (layers/...reallocation.py); imported here so there's a single source of truth.
from layers.layer3_recommendation.reallocation import (
    ACTION_EFFECT, BASELINE_ACTION, _clip, _base_pay_prob, _action_key)


def _load(db) -> pd.DataFrame:
    return pd.read_sql_query("""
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


def run(n_sims: int = 400):
    db = get_connection()
    df = _load(db)
    db.close()

    seg, rec_action, p_rec, p_base = [], [], [], []
    for r in df.itertuples():
        d = recommend_channel(r.outstanding_balance, r.propensity_score, r.commitment_type)
        s = assign_segment(r.outstanding_balance, r.propensity_score, r.commitment_type)['segment']
        a = _action_key(d)
        p0 = _base_pay_prob(r.tier, r.commitment_type,
                            r.promise_reliability_index, r.has_promise_history)
        seg.append(s)
        rec_action.append(a)
        p_rec.append(_clip(p0 + ACTION_EFFECT[s][a]))
        p_base.append(_clip(p0 + ACTION_EFFECT[s][BASELINE_ACTION]))

    df['segment'] = seg
    df['rec_action'] = rec_action
    df['p_rec'] = p_rec
    df['p_base'] = p_base

    # Monte-Carlo paired outcomes for a confidence interval on the recovered uplift.
    rng = np.random.default_rng(42)
    pr = df['p_rec'].to_numpy()
    pb = df['p_base'].to_numpy()
    segments = df['segment'].to_numpy()
    seg_order = sorted(set(seg), key=lambda x: SEGMENTS[x][0])
    masks = {s: (segments == s) for s in seg_order}

    sim_uplift = {s: [] for s in seg_order}
    sim_total = []
    for _ in range(n_sims):
        u = rng.random(len(pr))
        diff = (u < pr).astype(float) - (u < pb).astype(float)   # paired
        sim_total.append(diff.mean())
        for s in seg_order:
            sim_uplift[s].append(diff[masks[s]].mean())

    print("AUTHORED action effectiveness (pp shift on pay-probability) — our assumption:")
    print(f"  baseline = blanket {BASELINE_ACTION} to everyone")
    print(f"  {'segment':28} HUMAN  BOT   SMS   NONE")
    for s in seg_order:
        e = ACTION_EFFECT[s]
        print(f"  {s:28}{e['HUMAN_CALL']:+5.0%}{e['BOT_CALL']:+6.0%}{e['SMS']:+6.0%}{e['NONE']:+6.0%}")

    print("\n" + "=" * 78)
    print("PER-SEGMENT UPLIFT — recommended action vs blanket-SMS baseline")
    print("=" * 78)
    print(f"{'segment':28}{'n':>4}{'top action':>13}{'planted':>9}{'measured (95% CI)':>22}")
    for s in seg_order:
        sub = df[df['segment'] == s]
        n = len(sub)
        top = sub['rec_action'].mode().iat[0] if n else '—'
        planted = (sub['p_rec'] - sub['p_base']).mean() * 100
        arr = np.array(sim_uplift[s]) * 100
        lo, hi = np.percentile(arr, [2.5, 97.5])
        detect = "  ✓" if lo > 0 else ("  ✗" if hi < 0 else "  ~")
        print(f"{s:28}{n:>4}{top:>13}{planted:>+8.1f}p"
              f"{arr.mean():>+9.1f} [{lo:+.1f},{hi:+.1f}]{detect}")

    tot = np.array(sim_total) * 100
    tlo, thi = np.percentile(tot, [2.5, 97.5])
    print("-" * 78)
    print(f"{'PORTFOLIO':28}{len(df):>4}{'':>13}"
          f"{((df['p_rec']-df['p_base']).mean()*100):>+8.1f}p"
          f"{tot.mean():>+9.1f} [{tlo:+.1f},{thi:+.1f}]")
    print("\n✓ = CI excludes 0 (recoverable here)   ~ = straddles 0 (too few/too small)")
    print("Note: effect sizes are AUTHORED, not learned — this shows recoverability of a")
    print("planted effect per segment, not real-world uplift. Baseline = blanket SMS.")


if __name__ == '__main__':
    run()
