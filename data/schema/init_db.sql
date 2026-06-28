-- Mind AI Collections — SQLite-compatible schema
-- Note: JSONB → TEXT for SQLite dev; swap to JSONB when migrating to Postgres
-- Note: BOOLEAN stored as INTEGER (0/1) in SQLite

CREATE TABLE IF NOT EXISTS accounts (
    account_id          TEXT PRIMARY KEY,
    outstanding_balance REAL,
    days_past_due       INTEGER,
    dti_ratio           REAL,
    dti_not_disclosed   INTEGER DEFAULT 0,       -- 0=disclosed, 1=not disclosed (avoidance signal)
    missed_payments     INTEGER,
    account_age_months  INTEGER,
    credit_lines        INTEGER,
    segment             TEXT,                    -- LOW/MEDIUM/HIGH/CRITICAL
    job_category        TEXT,
    loan_purpose        TEXT,
    property_value      REAL,
    created_at          TEXT DEFAULT (datetime('now')),
    updated_at          TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS interactions (
    interaction_id      TEXT PRIMARY KEY,
    account_id          TEXT REFERENCES accounts(account_id),
    channel             TEXT,
    contact_date        TEXT,
    contact_outcome     TEXT,
    agent_id            TEXT,
    duration_seconds    INTEGER,
    created_at          TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS transcripts (
    transcript_id       TEXT PRIMARY KEY,
    interaction_id      TEXT REFERENCES interactions(interaction_id),
    account_id          TEXT REFERENCES accounts(account_id),
    raw_text            TEXT,
    source              TEXT,
    processed           INTEGER DEFAULT 0,       -- 0=unprocessed, 1=processed, -1=failed
    created_at          TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS transcript_intel (
    intel_id                    TEXT PRIMARY KEY,
    transcript_id               TEXT REFERENCES transcripts(transcript_id),
    account_id                  TEXT REFERENCES accounts(account_id),
    sentiment_opening           TEXT,
    sentiment_midcall           TEXT,
    sentiment_close             TEXT,
    sentiment_trajectory        TEXT,
    commitment_type             TEXT,
    promise_amount              REAL,
    promise_date                TEXT,
    promise_kept                INTEGER,
    call_dropped                INTEGER DEFAULT 0,
    topic_redirects             INTEGER DEFAULT 0,
    contact_avoidance_score     REAL,
    objection_type              TEXT,
    objection_detail            TEXT,
    agent_adherence_score       REAL,
    agent_empathy_score         REAL,
    strategy_appropriate        INTEGER,
    -- Fix: NULL means no history; 0.5 was conflating "no data" with "50% reliability"
    promise_reliability_index   REAL,            -- NULL until first promise made + resolved
    has_promise_history         INTEGER DEFAULT 0, -- 0=no prior promises, 1=has history
    extracted_at                TEXT DEFAULT (datetime('now')),
    model_version               TEXT,
    extraction_failed           INTEGER DEFAULT 0,
    raw_claude_output           TEXT             -- preserved for debugging failed extractions
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id       TEXT PRIMARY KEY,
    account_id          TEXT REFERENCES accounts(account_id),
    propensity_score    REAL,
    risk_tier           TEXT,
    best_channel        TEXT,
    best_window_start   INTEGER,
    best_window_end     INTEGER,
    key_drivers         TEXT,                    -- JSON string (TEXT in SQLite, JSONB in Postgres)
    model_version       TEXT,
    prediction_date     TEXT,
    created_at          TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS recommendations (
    recommendation_id   TEXT PRIMARY KEY,
    account_id          TEXT REFERENCES accounts(account_id),
    prediction_id       TEXT REFERENCES predictions(prediction_id),
    action_type         TEXT,
    action_rationale    TEXT,
    priority_rank       INTEGER,
    confidence_score    REAL,
    recommended_at      TEXT DEFAULT (datetime('now')),
    actioned            INTEGER DEFAULT 0,
    outcome             TEXT,
    -- track which selection mode was used
    selection_mode      TEXT DEFAULT 'COLD'      -- COLD=rule-based, WARM=collaborative-filter
);

CREATE TABLE IF NOT EXISTS model_versions (
    version_id          TEXT PRIMARY KEY,
    model_type          TEXT,
    trained_at          TEXT,
    training_records    INTEGER,
    catch_rate          REAL,
    false_alarm_rate    REAL,
    transcript_features_included INTEGER DEFAULT 0,
    model_path          TEXT,                    -- filesystem path to serialised model
    is_active           INTEGER DEFAULT 0,       -- 1 = currently loaded by scoring agent
    notes               TEXT
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id                  TEXT PRIMARY KEY,
    run_date                TEXT,
    started_at              TEXT,
    finished_at             TEXT,
    duration_seconds        REAL,
    status                  TEXT,           -- SUCCESS / PARTIAL / FAILED
    accounts_scored         INTEGER DEFAULT 0,
    transcripts_processed   INTEGER DEFAULT 0,
    recommendations_made    INTEGER DEFAULT 0,
    extraction_failures     INTEGER DEFAULT 0,
    selection_mode          TEXT,           -- COLD / WARM / MIXED
    token_ingestion         INTEGER DEFAULT 0,
    token_strategy          INTEGER DEFAULT 0,
    token_total             INTEGER DEFAULT 0,
    token_budget            INTEGER DEFAULT 0,
    error_count             INTEGER DEFAULT 0,
    errors_json             TEXT,           -- JSON array of error strings
    catch_rate_snapshot     REAL,           -- active model catch rate at run time
    model_version_active    TEXT            -- which model version was loaded
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_pipeline_runs_date ON pipeline_runs(run_date);
CREATE INDEX IF NOT EXISTS idx_accounts_segment ON accounts(segment);
CREATE INDEX IF NOT EXISTS idx_accounts_dpd ON accounts(days_past_due);
CREATE INDEX IF NOT EXISTS idx_interactions_account ON interactions(account_id);
CREATE INDEX IF NOT EXISTS idx_transcripts_unprocessed ON transcripts(processed) WHERE processed = 0;
CREATE INDEX IF NOT EXISTS idx_predictions_date ON predictions(prediction_date, account_id);
CREATE INDEX IF NOT EXISTS idx_recommendations_priority ON recommendations(priority_rank, actioned);
CREATE INDEX IF NOT EXISTS idx_model_versions_active ON model_versions(is_active);
