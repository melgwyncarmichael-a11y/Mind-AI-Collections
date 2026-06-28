# Mind AI Collections — Findings

> Honest record of what we tested and found. **All data is synthetic and parts of the
> data-generating process were authored by us** (outcomes, action-effect sizes). So these
> results show whether the *architecture can recover and exploit a planted signal*, not
> real-world performance. Numbers below are from the synthetic 500-account book.

---

## 1. Hypothesis: do transcript signals improve the propensity model?

**Claim tested:** adding transcript behavioural features (commitment type, contact
avoidance, sentiment, promise reliability) to a structural propensity model improves the
default catch rate.

**The arc** (Decision Tree, depth 5; Phase 1 = structural, Phase 2 = + transcript;
both trained on the *same* rewired outcomes — only the feature set differs):

| Scope | Catch-rate lift (P1→P2) | Transcript share of importance | `days_past_due` importance |
|---|---|---|---|
| All 500 accounts | **−12 pp** | 1% | 77% |
| Transcript-bearing only, n=74 | −4 pp ± 15 | 23% | 77% |
| Transcript-bearing only, n=300 | **+3.6 pp ± 9** | 16% | **57%** |

`days_past_due` importance fell **90% → 77% → 69% → 57%** as transcript coverage grew —
behaviour displacing the structural proxy is the hypothesis playing out.

**Verdict (paired per-fold t-test, n=300):** mean lift **+3.6 pp**, folds won/tied/lost
**19/20/11**, **p = 0.024 → SUPPORTED**. The unpaired ±bands hid it; the paired test
(fold difficulty cancels) revealed a small but significant edge.

**Caveats:** effect is modest; p is approximate (repeated-CV folds aren't independent);
outcomes were rewired by us to depend on behaviour, so this is recoverability, not proof
behaviour drives real payment. Two methodological traps avoided: **dilution** (don't test
on accounts with no transcript) and **small-sample noise** (use coverage + paired CV).

---

## 2. Per-segment treatment uplift

**Question:** does acting on the recommendation improve recovery, and where? Measured vs a
blanket-SMS (no-targeting) baseline, with an **authored** action-effectiveness matrix the
system does not see.

**Finding:** uplift is **recoverable in the large segments** and concentrated where a human
call genuinely helps (Forbearance, Dispute, Escalation, Priority). Small segments straddle
zero — the same sample-size lesson. The honest framing: the tool's value is *visibility and
decision support*, not oracle prediction.

---

## 3. Human-in-the-loop feedback loop + reallocation gate

**Design (chosen with the user):** optimise **recovery per human-hour**; **fixed daily
human-call budget** (zero-sum); the loop **proposes**, the manager **approves/adjusts per
segment (floors & caps)** before anything moves. Learning = per-segment human-vs-bot uplift
estimated from outcomes with explicit exploration (so no segment starves).

**Tradeoff the gate makes visible** (steady-state £ per human-call):

| Allocation | £ / human-call | vs efficiency-only |
|---|---|---|
| Efficiency-only (no floor) | £2,944 | — |
| Floor on Forbearance (true +15pp uplift) | £3,497 | **+19% (a gain)** |
| Floor on Priority-Bot (true +2pp uplift) | £2,809 | **−5% (a real cost)** |

So a duty-of-care floor *can* be near-free (when the protected segment is high-uplift) or a
real cost (when it's low-uplift). The gate's job is to put that number in front of the human.
Implementation note: a naive value-weighted optimiser starved high-uplift/low-value
segments; fixed with explicit, value-independent exploration.

---

## 4. Segmentation taxonomy (8 segments)

Commitment-driven operational tracks take precedence, then value × propensity:

| Priority | Segment | Assigned when |
|---|---|---|
| 1 | Priority Recovery — Human | value ≥ £30k (cooperative) |
| 2 | Priority Recovery — Bot | value £20k–£30k |
| 2 | Dispute Resolution | debt disputed |
| 3 | Escalation Track | avoidance + med/high value |
| 3 | Forbearance / Plan | hardship + med/high value |
| 4 | Self-Cure | likely to pay + low value |
| 5 | Watch / Nurture | the middle |
| 6 | Write-Off Review | low value + low propensity, or low-value hardship |

On the synthetic book, **Priority Recovery (~10% of accounts) holds ~34% of value at risk** —
the classic collections concentration. Every account carries a deterministic "why this
segment" reason; top-20 worklist accounts get an LLM rationale that names the segment.

---

## Standing limitations (for any public writeup)

- **Synthetic data**, partly authored — catch rate and uplift are not real-world figures.
- Some accounts pin at propensity **1.00** — the synthetic data is more separable than reality.
- Per-segment samples are **small**; estimates are noisy (which is itself the argument for a
  human gate over auto-reallocation).
- Band thresholds (£5k/£20k/£30k, 0.35/0.65) and the effect matrix are **assumptions**, not
  tuned to a real book.

---

## What real data would require (not built — scope note)

This was a concept test on synthetic data; making the numbers real would need three feeds
to replace the three synthetic generators, plus an action log:

| Feed | Replaces | Fields needed |
|---|---|---|
| **Accounts / structural** (collections system / CRM) | `generate_accounts.py` | balance, days past due, DTI (+ disclosed flag), missed payments, account age, credit lines, tier, job category, loan purpose, property value (~10–12 fields) |
| **Call transcripts** (call recording → transcription) | `generate_transcripts.py` | account id, timestamp, channel, transcript text, contact outcome. Needs a Whisper-style transcription step if only audio exists. |
| **Outcomes** (payment records) | the authored outcome draw | did the account pay within 30 days, amount, date |
| **Action log** (for uplift/feedback) | — | what action was taken, bot vs human, linked to the outcome |

**Volume estimates** (order-of-magnitude, derived from the noise we actually observed —
the band was ±15pp at n=74 and ±9pp at n=300, so noise ≈ 1/√n):

- **Catch-rate hypothesis:** to detect a ~3–4pp lift at ~95% confidence (band ≈ ±4pp) needs on
  the order of **1,000–1,500 transcript-bearing accounts with known 30-day outcomes**.
- **Per-segment uplift:** small segments straddled zero at 10–30 accounts. Stable per-segment
  estimates need ~**100+ accounts per segment per action arm** → roughly **1,500–2,500 actioned
  accounts with outcomes**, accumulated over time.
- **Book size:** if ~30–60% of accounts have a recent call, getting ~1,500 transcript-bearing
  accounts implies a book of **~3,000–5,000 accounts**.
- **Time:** outcomes need a 30-day window, and history features (promise reliability) need
  repeat interactions — so the feedback/uplift learning needs **~3–6 monthly cycles** to mature.

Caveat: real effect sizes could be smaller (needing *more* data) or larger (needing less);
these are planning figures, not guarantees. Real debtor data also triggers the compliance
path — switch `LLM_PROVIDER` to Anthropic (GDPR/FCA), since DeepSeek routes outside the EU/UK.
