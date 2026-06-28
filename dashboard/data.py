"""Data layer for the dashboard: DB reads + the assembled Action Board frame."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from config.db_config import get_connection, DB_PATH
from layers.layer3_recommendation.channel_strategy import recommend_channel
from layers.layer3_recommendation.segmentation import assign_segment
from dashboard.theme import action_label


def read_df(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run a query → DataFrame. Returns empty on missing DB; logs real errors to stderr
    (so a blank panel is diagnosable) rather than swallowing them silently."""
    if not Path(DB_PATH).exists():
        return pd.DataFrame()
    try:
        conn = get_connection()
        df = pd.read_sql_query(sql, conn, params=params)
        conn.close()
        return df
    except Exception as e:
        print(f"[dashboard] read_df failed: {e}\n  SQL: {sql.strip().splitlines()[0]}…",
              file=sys.stderr)
        return pd.DataFrame()


def scalar(sql: str, params: tuple = ()):
    df = read_df(sql, params)
    return None if df.empty else df.iloc[0, 0]


@st.cache_data(ttl=10)
def build_action_board() -> pd.DataFrame:
    """All scored accounts + latest transcript signal, with the channel decision applied."""
    df = read_df("""
        SELECT a.account_id, a.outstanding_balance, a.days_past_due, a.segment,
               p.propensity_score, p.risk_tier, ti.commitment_type, ti.sentiment_trajectory
        FROM accounts a
        JOIN (
            SELECT account_id, MAX(created_at) AS latest
            FROM predictions GROUP BY account_id
        ) lp ON a.account_id = lp.account_id
        JOIN predictions p ON p.account_id = a.account_id AND p.created_at = lp.latest
        LEFT JOIN transcript_intel ti ON ti.account_id = a.account_id
            AND ti.extraction_failed = 0
            AND ti.extracted_at = (
                SELECT MAX(ti2.extracted_at) FROM transcript_intel ti2
                WHERE ti2.account_id = a.account_id AND ti2.extraction_failed = 0)
    """)
    if df.empty:
        return df

    decisions = df.apply(
        lambda r: recommend_channel(
            r['outstanding_balance'], r['propensity_score'], r['commitment_type']),
        axis=1, result_type='expand')
    df = pd.concat([df, decisions], axis=1)
    df['action'] = df.apply(lambda r: action_label(r['channel'], r['agent']), axis=1)
    seg_dicts = df.apply(
        lambda r: assign_segment(
            r['outstanding_balance'], r['propensity_score'], r['commitment_type']),
        axis=1)
    df['segment'] = seg_dicts.map(lambda d: d['segment'])
    df['segment_reason'] = seg_dicts.map(lambda d: d['reason'])
    df = df.sort_values('value_at_risk', ascending=False).reset_index(drop=True)
    df.insert(0, 'rank', df.index + 1)
    return df
