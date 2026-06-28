# Mind AI Collections Intelligence System

MIT capstone proof-of-concept. Combines ML propensity scoring, LLM transcript intelligence, and collaborative filtering to recommend collections treatment actions. Built on SQLite, scikit-learn, LangGraph, and the Claude API.

## Hypothesis

> Does adding transcript behavioural signals (commitment type, avoidance patterns, sentiment trajectory) to a propensity model improve the 76% default catch rate baseline from a prior credit risk model?

Phase 1 model uses structural features only. Phase 2 adds Claude-extracted transcript signals. The improvement (or lack of it) is the research contribution.

---

## Quick Start

Double-click **`Launch Mind AI.command`** in Finder. On first run it builds the database
(free — accounts + bootstrap model, no API calls) and opens the dashboard at
`localhost:8501`. It deliberately skips transcript generation (the only paid step) — run
that yourself when you want the transcript panels populated.

## Run Order (Critical)

Must be run in this sequence — later steps depend on earlier ones:

```bash
cd ~/Desktop/Personal\ AI\ projects/Mind\ AI

# 1. Install dependencies
pip install langgraph langchain-core scikit-learn pandas loguru python-dotenv openai anthropic

# 2. Set API key in .env (DeepSeek is the default provider)
echo "DEEPSEEK_API_KEY=sk-..." > .env
#   To use Claude instead:  export LLM_PROVIDER=anthropic  and set ANTHROPIC_API_KEY

# 3. Seed accounts and bootstrap the first model
python -m synthetic_generation.generate_accounts
python -c "
from config.db_config import get_connection
from layers.layer1_scoring.model_train import bootstrap_first_model
bootstrap_first_model(get_connection())
"

# 4. Generate 80 synthetic transcripts (~$0.20 DeepSeek / ~$0.96 Sonnet)
python -m synthetic_generation.generate_transcripts

# 5. Run the daily pipeline (extracts transcripts, scores accounts, recommends actions)
python -m agents.orchestrator

# 6. Validate extraction accuracy (target >85% per commitment type)
python -m layers.layer2_intel.validation --detail

# 7. Seed actioned outcomes so CF WARM mode can activate (needs 100+)
python -m synthetic_generation.generate_outcomes --mode seed --n 150

# 8. Weekly retraining (run manually or schedule)
python -m layers.layer1_scoring.model_retrain

# 9. Dashboard (once streamlit is installed)
streamlit run dashboard/app.py
```

---

## Architecture — Four Layers

```
SETUP (once)
  generate_accounts.py → 300 synthetic accounts in SQLite
  bootstrap_first_model() → synthetic outcomes → Phase 1 model → model_versions seeded

DAILY PIPELINE (LangGraph StateGraph)
  START → ingestion_agent → scoring_agent → strategy_agent → reporting_agent → END

  ingestion_agent   (Haiku)    Extract 15 behavioural signals from call transcripts
  scoring_agent     (DT, $0)   Propensity score + tier + contact window + key drivers
  strategy_agent    (Haiku/$0) COLD mode (<100 outcomes): rule matrix | WARM: CF similarity
  reporting_agent   ($0)       Top-20 worklist → reports/daily_YYYY-MM-DD.txt
                               + writes one row to pipeline_runs for the dashboard

WEEKLY RETRAINING
  generate_outcomes.py --mode update → model_retrain.py → _maybe_rollback()

OBSERVABILITY (demo only)
  streamlit run dashboard/app.py → localhost:8501 → reads SQLite directly
```

---

## File Map

```
config/
  db_config.py              SQLite connection (WAL mode, foreign keys ON), init_database()
  agent_config.py           LLM_PROVIDER toggle, MODELS, TOKEN_BUDGETS, COLD_START_THRESHOLD=100
  llm_client.py             Provider-agnostic complete(); only file importing an LLM SDK. Lazy init.
  model_config.py           PHASE1_FEATURES, PHASE2_FEATURES, DECISION_TREE_CONFIG, ordinal maps
  synthetic_generation.py   Re-exports OUTCOME_WEIGHTS from generate_accounts.py

data/schema/init_db.sql     All 9 tables. TEXT not JSONB, INTEGER not BOOLEAN (SQLite compat)
data/models/                Auto-created. Stores MDL-XXXXXXXX.pkl pickle files

synthetic_generation/
  generate_accounts.py      500 accounts, tier distribution LOW 35% / MED 30% / HIGH 25% / CRIT 10%
  generate_transcripts.py   80 transcripts via configured LLM. Ground truth in source JSON column.
  generate_outcomes.py      seed mode: bulk synthetic outcomes to cross 100-outcome threshold
                            update mode: resolve outcomes for recommendations 30+ days old
  generate_history_cohort.py  Gives ~30 accounts PRIOR promise calls (broken/mixed/reliable)
                            so promise_reliability_index / has_promise_history get signal.

experiments/
  phase2_comparison.py      Phase 1 vs Phase 2 hypothesis test. --rewire makes outcomes depend
                            on behaviour; --subset restricts to transcript-bearing accounts (CV).
  run_phase2_chain.sh       Driver: wait for generation -> extract -> cohort -> rewire -> compare.

layers/layer1_scoring/
  feature_engineering.py    build_feature_vector(account, db_conn, phase=1|2)
  model_train.py            train_model(), bootstrap_first_model(), _maybe_rollback()
  model_predict.py          load_current_model(), extract_decision_path(), predict_contact_window()
  model_retrain.py          trigger_retrain_if_ready() — checks 50+ new outcomes since last run

layers/layer2_intel/
  prompts.py                EXTRACTION_SYSTEM_PROMPT (15-field JSON schema, strict JSON-only)
                            GENERATION_SYSTEM_PROMPT, RATIONALE_SYSTEM_PROMPT
  extraction.py             extract_transcript_intel() with JSON error handling
                            calculate_promise_reliability_index() → (float|None, int)
  validation.py             Accuracy vs ground truth. Target >85% per commitment type.
                            Ground truth read from transcripts.source JSON column.

layers/layer3_recommendation/
  treatment_catalogue.py    7 strategies + COLD_START_TREATMENT_MATRIX (24 tier×commitment rules)
  collaborative_filter.py   recommend_treatment() → COLD or WARM mode
                            WARM: same tier + propensity ±0.15 band → score by outcomes
  rationale_generator.py    generate_rationale() (LLM) + template_rationale() (deterministic).
                            strategy_agent calls the LLM only for the top-20 accounts by Value
                            at Risk; the rest get the template. Keeps strategy tokens ~6k/run.
  channel_strategy.py       recommend_channel(value, score, commitment) → channel + agent + strategy.
                            Strategic presentation layer: value×pay grid → SMS/VOICE/LEAVE OUT,
                            VOICE + HARDSHIP/DISPUTE/AVOIDANCE → HUMAN else BOT. Ranks by Value at Risk.

agents/
  orchestrator.py           LangGraph StateGraph + _log_pipeline_run() to pipeline_runs table
  ingestion_agent.py        Drives layer2_intel extraction for unprocessed transcripts
  scoring_agent.py          Drives layer1_scoring for all accounts
  strategy_agent.py         Drives layer3_recommendation per account
  reporting_agent.py        SQL join → top-20 → reports/daily_YYYY-MM-DD.txt

dashboard/
  app.py                    Streamlit. Headline = Action Board (worklist ranked by Value at Risk,
                            channel+agent+strategy per account, Top 3/10/All, value×pay scatter).
                            Then Account Explorer + diagnostics tabs (Runs / Extraction / Model).
                            Reads SQLite, applies recommend_channel() live, no external services.
```

---

## Database Schema (9 tables)

| Table | Purpose |
|---|---|
| `accounts` | 300 synthetic accounts with structural features |
| `interactions` | Contact attempts per account (channel, outcome, date) |
| `transcripts` | Raw transcript text. `processed`: 0=pending, 1=done, -1=failed. `source` stores ground truth JSON for synthetic transcripts. |
| `transcript_intel` | Claude extraction output. `extraction_failed=1` + `raw_claude_output` preserved on parse errors. |
| `predictions` | Propensity score, risk tier, contact window, key_drivers JSON per account per run |
| `recommendations` | Treatment actions. `selection_mode` = COLD or WARM. `actioned` + `outcome` drive retraining. |
| `model_versions` | All trained models. `is_active=1` on exactly one row. `model_path` points to `.pkl`. |
| `pipeline_runs` | One row per daily pipeline run. Feeds the observability dashboard. |

All BOOLEAN → INTEGER, all JSONB → TEXT. Swap to JSONB on Postgres migration.

---

## Key Design Decisions — Do Not Change Without Reading This

**1. Absence of data is always a signal, never a gap.**
- `dti_not_disclosed` (21.3% of accounts have no DTI) — binary feature, NOT imputed
- `property_value_missing` — binary feature, NOT imputed
- `promise_reliability_index` stores NULL (not 0.5) when no promise history
- `has_promise_history=0` is the separate binary signal for that absence
- This mirrors the DEBTINC_missing flag insight from the original HMEQ credit model

**2. COLD/WARM dual mode in Layer 3.**
- `COLD_START_THRESHOLD = 100` actioned outcomes (config/agent_config.py)
- Below threshold: COLD_START_TREATMENT_MATRIX lookup, no LLM call
- Above threshold: CF similarity on (tier × propensity ±0.15 band)
- `selection_mode` stored per recommendation row so transition is auditable
- CF pads to 3 options using cold-start fallbacks if similar accounts are sparse

**3. Model rollback logic.**
- `_maybe_rollback()` runs after every `train_model()` call
- If new catch_rate drops >5pp vs best historical: restore best model's `is_active=1`
- New model is still saved — never deleted (audit trail)
- `rollback_threshold = 0.05` in RETRAINING_CONFIG

**4. `min_samples_leaf=10` not 18.**
- Original credit model used 18, calibrated for ~4,800 HMEQ records
- Reduced to 10 for ~400-record training set
- Do not increase back to 18 unless training data grows past ~2,000 records

**5. `bootstrap_first_model()` must run before the pipeline.**
- Generates synthetic outcomes for all accounts, trains Phase 1 model, seeds `model_versions`
- Chicken-and-egg: pipeline needs a model to score; model needs outcomes to train
- Bootstrap breaks the cycle with synthetic outcomes based on OUTCOME_WEIGHTS

**6. `extract_decision_path()` returns JSON string, not a Python object.**
- Stored in `predictions.key_drivers` as TEXT (SQLite)
- Parse with `json.loads()` before displaying

**7. `predict_contact_window()` is a stub until real interaction data accumulates.**
- Currently: job_category + DPD → rule-based channel + hours
- Upgrades automatically once `interactions` table has enough CONNECTED records by hour

**8. `generate_rationale()` never raises.**
- Any API failure returns a fallback template string
- This is intentional — a missing rationale should not block the pipeline

**9. Segment and channel action can differ — by design.**
- The `segment` is the strategic TRACK (what kind of case); the channel action is today's
  cheapest effective step. They are NOT required to match.
- Example: a low-value HARDSHIP account likely to pay → segment `Forbearance / Plan` but
  action SMS (not human). Human effort is gated by the £30k value threshold, not by
  commitment type — per the recovery-per-human-hour principle.
- Guarded by `tests/test_consistency.py::test_forbearance_low_value_uses_sms_not_human`.
  Do not "fix" this to force Forbearance → human.

---

## Feature Reference

**Phase 1 — structural only (replicates ~76% baseline):**
`dti_ratio`, `dti_not_disclosed`, `days_past_due`, `missed_payments`,
`account_age_months`, `credit_lines`, `outstanding_balance`,
`property_value_missing`, `job_category_encoded`, `loan_purpose_encoded`

**Phase 2 — adds transcript signals (hypothesis test):**
`contact_avoidance_score`, `promise_reliability_index_filled` (0.5 imputed when no history),
`has_promise_history`, `sentiment_trajectory_encoded` (-1/0/1),
`commitment_type_encoded` (0=AVOIDANCE … 4=HARD_PROMISE),
`consecutive_no_contacts`, `days_since_last_promise`

**Commitment type ordinal encoding** (config/model_config.py):
AVOIDANCE=0, DEFLECTION=1, DISPUTE=2, HARDSHIP=3, SOFT_INTENT=3, HARD_PROMISE=4

**Sentiment trajectory encoding:**
DETERIORATING=-1, VOLATILE=0, STABLE=0, IMPROVING=1

---

## Generation Matrix (80 Transcripts)

5 transcripts per cell:

| Tier | Commitment Types |
|---|---|
| LOW | HARD_PROMISE, SOFT_INTENT, DEFLECTION, DISPUTE |
| MEDIUM | HARD_PROMISE, SOFT_INTENT, DEFLECTION, HARDSHIP |
| HIGH | SOFT_INTENT, DEFLECTION, DISPUTE, AVOIDANCE |
| CRITICAL | DEFLECTION, DISPUTE, HARDSHIP, AVOIDANCE |

Ground truth labels stored in `transcripts.source` as JSON:
`{"source": "synthetic", "tier": "LOW", "commitment_type": "HARD_PROMISE", "generation_idx": 0}`

`validation.py` reads this column to measure extraction accuracy without a separate label file.

---

## LLM Configuration

**Provider is toggled by the `LLM_PROVIDER` env var** (default `deepseek`). Set in
`config/agent_config.py`. No call site touches a provider SDK directly — they all go
through `complete()` in `config/llm_client.py`.

```python
# config/agent_config.py
LLM_PROVIDER = os.getenv('LLM_PROVIDER', 'deepseek')   # 'deepseek' or 'anthropic'
MODELS = _MODELS_BY_PROVIDER[LLM_PROVIDER]             # flat dict, MODELS['extraction'] etc.
```

| Provider | Models | When to use |
|---|---|---|
| `deepseek` (default) | `deepseek-chat` (V3) for all three roles | PoC. Cheaper, no Anthropic key needed. |
| `anthropic` | Haiku 4.5 (extraction/rationale), Sonnet 4.6 (generation) | **Before any real debtor data** — GDPR/FCA: DeepSeek routes outside EU/UK. |

Switch providers with one command, no code change:
```bash
export LLM_PROVIDER=anthropic    # then set ANTHROPIC_API_KEY
```

**`config/llm_client.py`** is the only file that imports a provider SDK. It exposes
`complete(model, system, user, max_tokens) -> str`. The client is created **lazily on
first call**, so importing it never fails — the non-LLM steps (scoring, reporting) run
even with no API key set. The credential error only surfaces if you actually call the LLM.

**DeepSeek JSON handling:** V3 has a ~5-8% strict-JSON failure rate vs ~1-2% for Haiku,
and often wraps output in ```json fences. `extraction.py` now strips fences
(`_strip_json_fences()`) before parsing, and falls back to `extraction_failed=1` with raw
output preserved on genuine parse errors. Do NOT use `deepseek-reasoner` (R1) — 10-30s
latency, overkill for extraction.

`.env` keys: `DEEPSEEK_API_KEY=...` (default) or `ANTHROPIC_API_KEY=...` (if switched).

---

## Token Budget

| Operation | Model | Max tokens | Notes |
|---|---|---|---|
| Extraction | Haiku | 500 | Bounded JSON schema |
| Rationale | Haiku | 300 | 2-sentence output |
| Generation | Sonnet | 900 | 400-600 word transcript |
| Daily pipeline ceiling | — | 50,000 | Alert threshold in agent_config.py |
| Daily pipeline expected | — | ~14,000 | ~20 extractions + rationales |

**Estimated total cost (Claude):** ~$7.25 for full build + 3 months running.
**Estimated total cost (DeepSeek):** ~$2.50 for full build + 3 months running.

---

## What Is and Isn't Built

**Built:**
- Full SQLite schema (9 tables) + DeepSeek/Anthropic provider toggle (`config/llm_client.py`)
- All synthetic generators: `generate_accounts.py`, `generate_transcripts.py`,
  `generate_outcomes.py`, `generate_synthetic_intel.py` (scales coverage),
  `generate_history_cohort.py` (prior-promise history)
- Layer 1: `feature_engineering.py`, `model_train.py`, `model_predict.py`, `model_retrain.py`
- Layer 2: `extraction.py`, `prompts.py`, `validation.py`
- Layer 3: `treatment_catalogue.py`, `collaborative_filter.py`, `rationale_generator.py`
  (top-20 LLM / template-for-rest), `channel_strategy.py` (value×propensity→channel+agent),
  `segmentation.py` (8-segment taxonomy + per-account reason + SEGMENT_RULES),
  `reallocation.py` (human-in-the-loop gate engine + authored synthetic effect model)
- All 4 LangGraph agents + orchestrator with pipeline_runs logging
- `dashboard/` — `app.py` (UI shell: Action Board · Portfolio Segments (+ definitions) ·
  Reallocation Gate · Account Explorer · diagnostics behind sidebar toggle) + `theme.py`
  (styling) + `data.py` (DB reads / board assembly). Plus `Launch Mind AI.command` (port 8520).
- `experiments/`: `phase2_comparison.py` (hypothesis test + paired CV), `uplift_test.py`
  (per-segment uplift), `feedback_loop.py` (human-in-the-loop reallocation gate), `RESULTS.md`
- Data populated: 500 accounts, 300 transcript-bearing (~83 real LLM + synthetic intel),
  ~110-account history cohort, bootstrap + scored model versions
- `tests/` — 70 tests, run `python3 -m pytest tests/ -q` (0.3s, no API, no real DB).
  `conftest.py` gives a temp-DB fixture (`temp_env`) that redirects DB/model/report dirs.
  Covers: channel_strategy, segmentation, rationale (LLM fallback), feature engineering,
  cross-module consistency + fuzz, extraction/ingestion (JSON fences, bad-JSON fallback,
  failed-extraction), and DB/pipeline paths (schema, promise reliability, phase-2 features,
  CF cold mode, bootstrap, scoring/strategy/reporting agents, run_pipeline). LLM stubbed.

**Hypothesis result (synthetic):** transcript features give a small but significant catch-rate
lift (+3.6pp, paired p=0.024) on transcript-bearing accounts. See `experiments/RESULTS.md`.

**Not yet built:**
- Real (non-synthetic) data path; band thresholds + effect matrix are untuned assumptions
  (requirements + volume estimates in `experiments/RESULTS.md`)

---

## Audit debt — RESOLVED (post-demo, 2026-06)

All four items from the dependency + architecture audit are fixed (tests stay 70/70 green):

1. **Dashboard split.** `dashboard/app.py` 557 → 427 lines; presentation extracted to
   `dashboard/theme.py` (palette, CSS, `hero_cards`, `scale`, `style_table`, `action_label`,
   `empty_hint`) and data to `dashboard/data.py` (`read_df`, `scalar`, `build_action_board`).

2. **Layering fixed.** The reallocation engine moved to
   `layers/layer3_recommendation/reallocation.py` (engine + the authored `ACTION_EFFECT`
   synthetic model). The dashboard now imports from `layers/` (correct direction);
   `experiments/feedback_loop.py` and `experiments/uplift_test.py` import from `layers/` too.

3. **`predictions` growth bounded.** `scoring_agent` now prunes predictions that are neither
   latest-per-account nor referenced by a recommendation (FK-safe; keeps training history).
   Reports `metrics['predictions_pruned']`. (Aggressive time-based retention is still a
   separate product decision.)

4. **`read_df` logs errors.** Now prints failures to stderr (still degrades gracefully on
   screen), so a blank panel is diagnosable. The inline `import numpy` in the gate is gone.

**Security hygiene:** never paste an API key into `.env` while a Claude Code session is
active — the harness echoes edited-file contents into the transcript. Set keys via a separate
terminal/editor with the session closed, or `export` them. `.env` is gitignored.

---

## Prior Work This Extends

**Project 1 — Decision Tree credit risk (HMEQ dataset)**
- Depth 5, min_samples_leaf=18, class_weight={0:1, 1:3}
- 76% catch rate, 39% false alarm rate — this project's baseline to beat
- Key insight: DEBTINC_missing flag (21.3% of records) drives 64.8% of decision weight

**Project 2 — Collaborative filtering (Amazon electronics)**
- 1,540 users × 5,689 products, optimised item-item CF
- RMSE 0.96, Recall 0.88, F1 0.859
- CF adapted here: account=user, treatment=item, payment outcome=rating
- scikit-surprise NOT used (numpy<2.0 constraint) — CF written from scratch
