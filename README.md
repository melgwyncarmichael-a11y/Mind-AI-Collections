# Mind AI — Collections Intelligence

A proof-of-concept that combines **ML propensity scoring**, **LLM transcript intelligence**,
and a **human-in-the-loop reallocation engine** to decide *who a collections team should
contact, how, and in what order* — turning a debt book into a prioritised, explainable
worklist.

> ⚠️ **All data in this repo is synthetic and partly authored.** Metrics here demonstrate that
> the *mechanism* works — they are **not** real-world performance figures. See
> [`experiments/RESULTS.md`](experiments/RESULTS.md) for the honest findings and caveats.

MIT capstone project. Stack: Python · SQLite · scikit-learn · LangGraph · Streamlit ·
DeepSeek / Claude (toggleable).

---

## The idea

Three layers feed one decision:

1. **Propensity model** (Decision Tree) — *will this account pay in the next 30 days?*
2. **Transcript intelligence** (LLM) — extracts behavioural signals from call transcripts:
   commitment type, contact-avoidance, sentiment, promise reliability.
3. **Channel + segmentation engine** — turns value × propensity (+ the transcript signal)
   into a single instruction per account: **SMS · bot call · human call · leave out**, an
   8-segment portfolio view, and a budget-aware human-call allocation the manager approves.

**Hypothesis tested:** do transcript signals improve the propensity model's catch rate?
On the synthetic data, transcript features gave a **small but statistically significant lift
(+3.6 pp, paired p = 0.024)** on transcript-bearing accounts — reached honestly after
rejecting a diluted and a noisy version first. Full write-up in `experiments/RESULTS.md`.

---

## Quickstart

```bash
# 1. install
python3 -m pip install -r requirements.txt        # or: requirements.lock for exact versions

# 2. add an API key (DeepSeek by default)
cp .env.example .env        # then put your key in DEEPSEEK_API_KEY=

# 3. run — builds the DB on first launch, opens the dashboard at localhost:8520
./"Launch Mind AI.command"
```

Manual setup (instead of the launcher):

```bash
python -m synthetic_generation.generate_accounts
python -c "from config.db_config import get_connection; from layers.layer1_scoring.model_train import bootstrap_first_model; bootstrap_first_model(get_connection())"
python -m synthetic_generation.generate_transcripts     # paid LLM step (~$0.20 DeepSeek)
python -m agents.orchestrator                           # score → recommend → report
streamlit run dashboard/app.py
```

## Dashboard

- **🎯 Action Board** — every account ranked by Value at Risk, with one recommended action.
- **🧩 Portfolio Segments** — the book grouped into 8 strategic segments (with definitions).
- **🔁 Reallocation Gate** — the loop proposes how to spend a fixed human-call budget; the
  manager adjusts floors/caps and approves. *AI proposes, human decides.*
- **🔎 Account Explorer** — drill into one account: problem → why → playbook.
- Engineer view (sidebar toggle): pipeline runs, extraction quality, model performance.

## Tests

```bash
python3 -m pytest tests/ -q     # 70 tests, no API calls, no real DB (uses a temp fixture)
```

## LLM provider

DeepSeek by default (OpenAI-compatible API). Switch to Claude with
`export LLM_PROVIDER=anthropic` and set `ANTHROPIC_API_KEY` — recommended before any real
debtor data (GDPR/FCA: DeepSeek routes outside the EU/UK).

## Layout

```
config/        DB + LLM client + model/agent config        layers/   the 3 ML/LLM/decision layers
synthetic_generation/  fake accounts, transcripts, outcomes  agents/   LangGraph pipeline
dashboard/     Streamlit UI (app · theme · data)            experiments/  hypothesis test, uplift, loop
tests/         pytest suite                                  data/schema/  SQLite schema
```

See [`CLAUDE.md`](CLAUDE.md) for detailed architecture, design decisions, and known debt.
