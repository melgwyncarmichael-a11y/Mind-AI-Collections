"""
CLI demo of the human-in-the-loop reallocation loop.

The engine now lives in layers/layer3_recommendation/reallocation.py (so the dashboard
depends on layers/, not on this experiments script). This file just drives the engine to
print the convergence + the per-segment tradeoff a manager would weigh at the gate.

Usage:
    python -m experiments.feedback_loop
"""

import numpy as np

from layers.layer3_recommendation.reallocation import (
    load_candidates, Loop, propose, simulate_round, TRUE_DELTA)
from layers.layer3_recommendation.segmentation import SEGMENTS


def run(rounds=15, budget=40, floors=None, caps=None, label="no override", seed=1):
    df = load_candidates()
    rng = np.random.default_rng(seed)
    loop = Loop()
    history = []
    last_count = {}

    for rd in range(1, rounds + 1):
        chosen, seg_count, _unused = propose(df, loop, budget, rng, floors, caps)
        _realised, marginal = simulate_round(df, chosen, loop, rng)
        errs = [abs(loop.estimate(s)[0] - TRUE_DELTA[s])
                for s in df['segment'].unique() if loop.nh.get(s, 0) >= 3 and loop.nb.get(s, 0) >= 3]
        history.append({'round': rd, 'per_call': marginal / budget,
                        'est_err': np.mean(errs) if errs else np.nan, 'counts': seg_count})
        last_count = seg_count

    print(f"\n=== Feedback loop [{label}] — budget {budget} human calls/round, {rounds} rounds ===")
    print(f"{'round':>6}{'£/human-call':>14}{'est error':>12}")
    for h in history[::max(1, rounds // 6)]:
        e = f"{h['est_err']*100:.1f}pp" if not np.isnan(h['est_err']) else "—"
        print(f"{h['round']:>6}{h['per_call']:>13,.0f}{e:>12}")

    print(f"\nGATE PROPOSAL (final round) — manager reviews before it goes live [{label}]:")
    print(f"  {'segment':28}{'human calls':>12}{'est Δ (human−bot)':>20}{'true Δ':>9}")
    for s in sorted(last_count, key=lambda s: SEGMENTS[s][0]):
        m, se = loop.estimate(s)
        print(f"  {s:28}{last_count[s]:>12}{f'{m*100:+.1f} ± {se*100:.1f}pp':>20}{TRUE_DELTA[s]*100:>+8.1f}p")
    print(f"  -> recovery per human-call (expected): £{history[-1]['per_call']:,.0f}")
    return history


def steady(history, k=8):
    """Steady-state recovery per human-call = mean of the last k rounds (less noisy)."""
    return float(np.mean([h['per_call'] for h in history[-k:]]))


if __name__ == '__main__':
    R = 20
    base = run(rounds=R, label="efficiency only")
    care = run(rounds=R, floors={'Forbearance / Plan': 12}, label="floor: Forbearance>=12 (true +15pp)")
    lowf = run(rounds=R, floors={'Priority Recovery — Bot': 12}, label="floor: Priority-Bot>=12 (true +2pp)")

    b, c, l = steady(base), steady(care), steady(lowf)
    print("\n" + "=" * 64)
    print("TRADEOFF COST the gate makes visible (steady-state £ per human-call):")
    print(f"  efficiency-only (no floor)            : £{b:,.0f}")
    print(f"  floor: Forbearance>=12 (high-uplift)  : £{c:,.0f}   ({(c-b)/b*100:+.0f}%  → {'gain' if c>=b else 'cost'})")
    print(f"  floor: Priority-Bot>=12 (low-uplift)  : £{l:,.0f}   ({(l-b)/b*100:+.0f}%  → {'gain' if l>=b else 'cost'})")
    print("\n  - Forcing a HIGH-uplift segment is ~free / a gain; forcing a LOW-uplift one is a real")
    print("    cost (displaces higher-recovery calls). The gate puts that number in front of the human.")
