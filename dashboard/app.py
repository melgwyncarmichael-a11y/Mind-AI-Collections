"""
Mind AI Collections — Action Board (demo, not production).

Reads everything from the local SQLite DB. No external services, no auth.
Run from the project root:

    streamlit run dashboard/app.py

The headline is the ACTION BOARD: every scored account ranked by Value at Risk,
each with one instruction — channel (SMS / bot call / human call / leave out) and
strategy. Human agents are reserved for accounts whose transcript shows HARDSHIP,
DISPUTE, or AVOIDANCE. Diagnostics tabs sit behind it for the technical audience.
"""

import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# streamlit runs this file as a script, so the project root isn't on sys.path.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.db_config import get_connection, DB_PATH  # noqa: E402
from config.agent_config import COLD_START_THRESHOLD  # noqa: E402
from layers.layer3_recommendation.segmentation import SEGMENTS, SEGMENT_RULES  # noqa: E402
from layers.layer3_recommendation.reallocation import (  # noqa: E402
    train_loop, propose, projected_per_call)
from dashboard.theme import (  # noqa: E402
    NAVY, TEAL, ACTION_COLORS, SEGMENT_COLORS, inject_css, hero_cards, scale,
    style_table, empty_hint)
from dashboard.data import read_df, scalar, build_action_board  # noqa: E402

st.set_page_config(page_title="Mind AI Collections", page_icon="📞", layout="wide")
inject_css()

# ----------------------------------------------------------------------------- header
st.markdown(
    '<div class="mind-header"><h1>📞 Mind AI — Collections Intelligence</h1>'
    '<p>Synthetic demo · ranked by Value at Risk · human agents reserved for the cases that need them</p>'
    '</div>', unsafe_allow_html=True)

if not Path(DB_PATH).exists():
    st.warning(
        "No database found yet. Run setup first:\n\n"
        "```\npython -m synthetic_generation.generate_accounts\n"
        "python -c \"from config.db_config import get_connection; "
        "from layers.layer1_scoring.model_train import bootstrap_first_model; "
        "bootstrap_first_model(get_connection())\"\npython -m agents.orchestrator\n```",
        icon="⚠️")
    st.stop()

board = build_action_board()

# KPI hero row — outcome-first
if board.empty:
    hero_cards([('Accounts', '—', 'run the pipeline', TEAL)])
else:
    total_var = board['value_at_risk'].sum()
    human_n = int((board['action'] == '📞 Human call').sum())
    auto_n = int(board['action'].isin(['💬 SMS', '🤖 Bot call']).sum())
    hero_cards([
        ('Accounts in book', f"{len(board):,}", 'scored today', TEAL),
        ('Total value at risk', f"£{total_var:,.0f}", "balance × P(won't pay)", NAVY),
        ('Human agents needed', f"{human_n}", f"of {len(board)} accounts", '#E8A33D'),
        ('Handled automatically', f"{auto_n}", f"{auto_n / len(board):.0%} of the book", '#2E9E6B'),
    ])

st.write("")

with st.sidebar:
    st.markdown("### 📞 Mind AI")
    show_diag = st.toggle(
        "🔧 Engineer view", value=False,
        help="Show pipeline runs, extraction quality, and model performance — "
             "diagnostics for the technical audience.")
    st.caption("Demo view: the manager workflow — Action Board → Segments → Reallocation Gate.")

_demo = ["🎯 Action Board", "🧩 Portfolio Segments", "🔁 Reallocation Gate", "🔎 Account Explorer"]
_diag = ["⚙️ Pipeline Runs", "🗣️ Extraction Quality", "📈 Model Performance"]
_tabs = st.tabs(_demo + (_diag if show_diag else []))
tab_board, tab_segments, tab_gate, tab_explore = _tabs[:4]
if show_diag:
    tab_runs, tab_extract, tab_model = _tabs[4], _tabs[5], _tabs[6]


# ============================================================ TAB 1 — Action Board
with tab_board:
    if board.empty:
        empty_hint("No scored accounts yet. Run `python -m agents.orchestrator`.")
    else:
        left, right = st.columns([3, 2])

        with left:
            st.subheader("Prioritised worklist")
            topn = st.radio("Show", ["Top 3", "Top 10", "All"], horizontal=True, index=1)
            n = {'Top 3': 3, 'Top 10': 10, 'All': len(board)}[topn]
            view = board.head(n).copy()

            disp = pd.DataFrame({
                '#': view['rank'],
                'Account': view['account_id'],
                'Value': view['outstanding_balance'].map(lambda x: f"£{x:,.0f}"),
                'Pay%': view['pay_to_pay_pct'].map(lambda x: f"{x}%"),
                'Value at Risk': view['value_at_risk'].map(lambda x: f"£{x:,.0f}"),
                'Action': view['action'],
                'Segment': view['segment'],
                'Strategy': view['strategy'],
            })
            st.dataframe(style_table(disp, action_col='Action', segment_col='Segment'),
                         use_container_width=True, hide_index=True)

            st.caption("Value at Risk = balance × P(won't pay). "
                       "📞 Human call only when the call shows HARDSHIP / DISPUTE / AVOIDANCE.")

        with right:
            st.subheader("Effort allocation")
            mix_df = board['action'].value_counts().reset_index()
            mix_df.columns = ['action', 'accounts']
            st.altair_chart(
                alt.Chart(mix_df).mark_bar(cornerRadiusEnd=4).encode(
                    x=alt.X('accounts:Q', title=None),
                    y=alt.Y('action:N', sort='-x', title=None),
                    color=alt.Color('action:N', scale=scale(ACTION_COLORS), legend=None),
                    tooltip=['action', 'accounts']).properties(height=170),
                use_container_width=True)

            st.markdown("**Value × pay-propensity map**")
            sc = board.rename(columns={'pay_to_pay_pct': 'likely_to_pay_pct',
                                       'outstanding_balance': 'debt_value'})
            st.altair_chart(
                alt.Chart(sc).mark_circle(size=85, opacity=0.65).encode(
                    x=alt.X('likely_to_pay_pct:Q', title='likely to pay %'),
                    y=alt.Y('debt_value:Q', title='debt value £', axis=alt.Axis(format='~s')),
                    color=alt.Color('action:N', scale=scale(ACTION_COLORS),
                                    legend=alt.Legend(orient='bottom', title=None)),
                    tooltip=['account_id', 'segment',
                             alt.Tooltip('debt_value:Q', format=',.0f'),
                             'likely_to_pay_pct']).properties(height=320).interactive(),
                use_container_width=True)


# ============================================================ TAB 2 — Portfolio Segments
with tab_segments:
    st.subheader("Portfolio by strategic segment")

    with st.expander("ℹ️ Segment definitions — what each group means and how it's assigned"):
        st.caption("Operational tracks (Forbearance / Dispute / Escalation) are assigned by the "
                   "transcript signal first; the rest split by value × propensity to pay. "
                   "Lower priority number = worked first.")
        st.dataframe(pd.DataFrame([
            {'Priority': SEGMENTS[s][0], 'Segment': s,
             'Assigned when': SEGMENT_RULES.get(s, ''), 'Strategic posture': SEGMENTS[s][1]}
            for s in sorted(SEGMENTS, key=lambda x: SEGMENTS[x][0])
        ]), use_container_width=True, hide_index=True)

    if board.empty:
        empty_hint("No scored accounts yet.")
    else:
        agg = (board.groupby('segment')
               .agg(accounts=('account_id', 'size'),
                    total_var=('value_at_risk', 'sum'),
                    avg_var=('value_at_risk', 'mean'))
               .reset_index())
        # order by the segment's strategic priority
        agg['priority'] = agg['segment'].map(lambda s: SEGMENTS.get(s, (9, ''))[0])
        agg = agg.sort_values('priority')

        total_var = board['value_at_risk'].sum()
        agg['% of value at risk'] = (agg['total_var'] / total_var * 100).round(0)

        left, right = st.columns([3, 2])
        with left:
            disp = pd.DataFrame({
                'Segment': agg['segment'],
                'Accounts': agg['accounts'],
                'Total VaR': agg['total_var'].map(lambda x: f"£{x:,.0f}"),
                '% of VaR': agg['% of value at risk'].map(lambda x: f"{x:.0f}%"),
                'Posture': agg['segment'].map(lambda s: SEGMENTS.get(s, (9, ''))[1]),
            })
            st.dataframe(style_table(disp, segment_col='Segment'),
                         use_container_width=True, hide_index=True)
            st.caption("Operational tracks (Forbearance / Dispute / Escalation) are assigned by the "
                       "transcript signal first; the rest split by value × propensity to pay.")
        with right:
            st.markdown("**Value at risk by segment**")
            st.altair_chart(
                alt.Chart(agg).mark_bar(cornerRadiusEnd=4).encode(
                    x=alt.X('total_var:Q', title='£ at risk', axis=alt.Axis(format='~s')),
                    y=alt.Y('segment:N', sort=alt.EncodingSortField('priority'), title=None),
                    color=alt.Color('segment:N', scale=scale(SEGMENT_COLORS), legend=None),
                    tooltip=['segment', alt.Tooltip('total_var:Q', format=',.0f'),
                             'accounts']).properties(height=250),
                use_container_width=True)
            st.markdown("**Accounts by segment**")
            st.altair_chart(
                alt.Chart(agg).mark_bar(cornerRadiusEnd=4).encode(
                    x=alt.X('accounts:Q', title=None),
                    y=alt.Y('segment:N', sort=alt.EncodingSortField('priority'), title=None),
                    color=alt.Color('segment:N', scale=scale(SEGMENT_COLORS), legend=None),
                    tooltip=['segment', 'accounts']).properties(height=250),
                use_container_width=True)

        seg_pick = st.selectbox("Inspect a segment", agg['segment'].tolist())
        members = board[board['segment'] == seg_pick].sort_values('value_at_risk', ascending=False)
        st.markdown(f"**{seg_pick}** — {len(members)} accounts · "
                    f"£{members['value_at_risk'].sum():,.0f} at risk")
        st.caption(f"Why this segment: {SEGMENTS.get(seg_pick, (0, ''))[1]}")
        members_disp = pd.DataFrame({
            'Account': members['account_id'],
            'Value': members['outstanding_balance'].map(lambda x: f"£{x:,.0f}"),
            'Pay%': members['pay_to_pay_pct'].map(lambda x: f"{x}%"),
            'Value at Risk': members['value_at_risk'].map(lambda x: f"£{x:,.0f}"),
            'Action': members['action'],
            'Why this account': members['segment_reason'],
        }).head(25)
        st.dataframe(style_table(members_disp, action_col='Action'),
                     use_container_width=True, hide_index=True)


# ============================================================ TAB 3 — Reallocation Gate
@st.cache_resource(show_spinner="Training the feedback loop…")
def _trained_loop():
    return train_loop(rounds=20, budget=40, seed=1)


with tab_gate:
    st.subheader("Reallocation proposal — manager reviews before it goes live")
    st.caption("The loop learned each segment's human-vs-bot uplift from outcomes and proposes how "
               "to spend a fixed human-call budget. Nothing reallocates until you approve. "
               "Optimises recovery per human-hour.")
    try:
        cand, loop = _trained_loop()
    except Exception as e:
        cand, loop = None, None
        empty_hint(f"Loop unavailable (needs scored accounts + transcripts): {e}")

    if cand is not None and not cand.empty:
        budget = st.slider("Human-call budget per day", 10, 80, 40, step=5)
        segs = sorted(cand['segment'].unique(), key=lambda s: SEGMENTS[s][0])

        st.markdown("**Your overrides** — set a floor (guaranteed minimum) or cap (maximum) per segment:")
        overrides = pd.DataFrame({'Segment': segs, 'Floor': 0, 'Cap': budget})
        edited = st.data_editor(
            overrides, hide_index=True, use_container_width=True,
            column_config={
                'Segment': st.column_config.TextColumn(disabled=True),
                'Floor': st.column_config.NumberColumn(min_value=0, max_value=budget, step=1),
                'Cap': st.column_config.NumberColumn(min_value=0, max_value=budget, step=1),
            })
        floors = {r.Segment: int(r.Floor) for r in edited.itertuples() if r.Floor > 0}
        caps = {r.Segment: int(r.Cap) for r in edited.itertuples() if r.Cap < budget}

        rng = np.random.default_rng(0)
        chosen, seg_count, _ = propose(cand, loop, budget, rng, floors, caps)
        chosen0, seg0, _ = propose(cand, loop, budget, rng, {}, {})   # efficiency-only baseline
        pc = projected_per_call(cand, loop, chosen, budget)
        pc0 = projected_per_call(cand, loop, chosen0, budget)

        m1, m2, m3 = st.columns(3)
        m1.metric("Projected £ / human-call", f"£{pc:,.0f}")
        m2.metric("Efficiency-only baseline", f"£{pc0:,.0f}")
        delta = pc - pc0
        m3.metric("Impact of your overrides", f"£{delta:,.0f}/call",
                  f"{(delta/pc0*100 if pc0 else 0):+.0f}%")

        rows = []
        for s in segs:
            mest, se = loop.estimate(s)
            rows.append({
                'Segment': s,
                'Proposed human calls': seg_count.get(s, 0),
                'Learned uplift': f"{mest*100:+.1f} ± {se*100:.0f}pp",
                'Confidence': '⚠️ thin' if se > 0.08 else '✓ ok',
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        if st.button("✅ Approve allocation", type="primary"):
            work = cand[cand['account_id'].isin(chosen)].copy()
            work['extra'] = work.apply(
                lambda r: max(0.0, loop.estimate(r['segment'])[0]) * r['balance'], axis=1)
            work = work.sort_values('extra', ascending=False).reset_index(drop=True)

            st.success(f"✅ Approved — {len(work)} human calls committed for today "
                       f"(of {len(cand)} voice-eligible accounts).")
            a1, a2 = st.columns(2)
            a1.metric("Human calls assigned", len(work))
            a2.metric("Expected extra recovery vs bots", f"£{work['extra'].sum():,.0f}")

            st.markdown("**📞 Today's human-call worklist** — hand these to your agents:")
            wl = pd.DataFrame({
                '#': range(1, len(work) + 1),
                'Account': work['account_id'],
                'Segment': work['segment'],
                'Balance': work['balance'].map(lambda x: f"£{x:,.0f}"),
                'Extra £ vs a bot call (est.)': work['extra'].map(lambda x: f"£{x:,.0f}"),
            })
            st.dataframe(style_table(wl, segment_col='Segment'),
                         use_container_width=True, hide_index=True)
            st.caption("These accounts won the human-call budget, ranked by expected extra recovery. "
                       "Everyone else is handled by a bot call or SMS. Synthetic demo figures.")

        st.caption("Projections use the loop's LEARNED estimates (not the true effects); the "
                   "confidence flag marks segments with thin data. The effect model is synthetic — "
                   "this shows the governance mechanism, not real-world recovery.")


# ============================================================ TAB 4 — Account Explorer
with tab_explore:
    st.subheader("Drill into one account — problem → why → playbook")
    if board.empty:
        empty_hint("No scored accounts yet.")
    else:
        labels = [
            f"#{r.rank} · {r.account_id} · £{r.outstanding_balance:,.0f} · {r.pay_to_pay_pct}% likely → {r.action}"
            for r in board.head(50).itertuples()
        ]
        idx = st.selectbox("Pick an account", range(len(labels)), format_func=lambda i: labels[i])
        row = board.iloc[idx]

        st.markdown(f"### {row['action']} — {row['strategy']}")
        st.caption(row['reason'])
        st.markdown(f"**Segment:** {row['segment']}")
        st.caption(f"Why this segment: {row['segment_reason']}")

        w1, w2 = st.columns(2)
        with w1:
            st.markdown("##### 🧮 Account signals · ML layer")
            st.markdown(
                f"- **{row['days_past_due']}** days past due\n"
                f"- **£{row['outstanding_balance']:,.0f}** outstanding ({row['value_band']} value)\n"
                f"- Pay-propensity: **{row['pay_to_pay_pct']}%** ({row['pay_band']} band)\n"
                f"- Risk tier: **{row['risk_tier']}**\n"
                f"- **Value at Risk: £{row['value_at_risk']:,.0f}**")
        with w2:
            st.markdown("##### 🗣️ Transcript pulse · GenAI layer")
            if pd.notna(row['commitment_type']):
                st.markdown(
                    f"- Commitment: **{row['commitment_type']}**\n"
                    f"- Sentiment: **{row['sentiment_trajectory']}**")
                if str(row['commitment_type']).upper() in {'HARDSHIP', 'DISPUTE', 'AVOIDANCE'}:
                    st.warning("Complex signal → routed to a **human agent**.", icon="📞")
                else:
                    st.info("Routine signal → stays **automated**.", icon="🤖")
            else:
                empty_hint("No transcript analysed yet — defaults to automated until one exists.")


# ===================================== DIAGNOSTICS (engineer view — hidden by default)
if show_diag:
    with tab_runs:
        st.subheader("Pipeline run history")
        runs = read_df("SELECT * FROM pipeline_runs ORDER BY finished_at DESC LIMIT 50")
        if runs.empty:
            empty_hint("No pipeline runs recorded. Run `python -m agents.orchestrator`.")
        else:
            st.dataframe(
                runs[['run_date', 'status', 'duration_seconds', 'accounts_scored',
                      'transcripts_processed', 'recommendations_made', 'selection_mode',
                      'token_total', 'error_count']],
                use_container_width=True, hide_index=True)
            st.markdown("**Token spend per run**")
            st.line_chart(runs[['finished_at', 'token_total', 'token_budget']].set_index('finished_at'))

    with tab_extract:
        st.subheader("Transcript extraction quality")
        intel = read_df(
            "SELECT commitment_type, sentiment_trajectory, extraction_failed FROM transcript_intel")
        if intel.empty:
            empty_hint("No transcripts extracted yet. Run `python -m agents.orchestrator`.")
        else:
            good = intel[intel['extraction_failed'] == 0]
            a, b = st.columns(2)
            with a:
                st.markdown("**Commitment type distribution**")
                if not good.empty:
                    st.bar_chart(good['commitment_type'].value_counts())
            with b:
                st.markdown("**Sentiment trajectory**")
                if not good.empty:
                    st.bar_chart(good['sentiment_trajectory'].value_counts())

            st.markdown("**Accuracy vs ground truth** (target 85%)")
            try:
                from layers.layer2_intel.validation import (
                    load_ground_truth, load_extractions, compute_metrics)
                conn = get_connection()
                gt = load_ground_truth(conn)
                if gt:
                    metrics = compute_metrics(gt, load_extractions(conn, list(gt.keys())))
                    conn.close()
                    st.metric("Overall commitment-type accuracy", f"{metrics['accuracy']:.0%}",
                              "✅ met" if metrics['target_met'] else "⚠️ below target")
                    per_class = pd.DataFrame([
                        {'commitment_type': k, 'accuracy': v['accuracy'], 'n': v['total']}
                        for k, v in metrics['per_class'].items()]).set_index('commitment_type')
                    st.bar_chart(per_class['accuracy'])
                else:
                    conn.close()
                    empty_hint("No synthetic ground-truth transcripts found to score against.")
            except Exception as e:
                empty_hint(f"Validation unavailable: {e}")

    with tab_model:
        st.subheader("Model performance over versions")
        versions = read_df(
            "SELECT version_id, trained_at, catch_rate, false_alarm_rate, "
            "training_records, transcript_features_included, is_active "
            "FROM model_versions ORDER BY trained_at ASC")
        if versions.empty:
            empty_hint("No models trained yet. Run bootstrap_first_model().")
        else:
            st.line_chart(versions[['trained_at', 'catch_rate', 'false_alarm_rate']]
                          .set_index('trained_at'))
            st.markdown("**Phase 1 vs Phase 2 — the hypothesis test**")
            versions['phase'] = versions['transcript_features_included'].map(
                {0: 'Phase 1 (structural)', 1: 'Phase 2 (+ transcript)'})
            st.dataframe(versions.groupby('phase')['catch_rate'].agg(['mean', 'max', 'count']),
                         use_container_width=True)
            actioned = scalar(
                "SELECT COUNT(*) FROM recommendations WHERE actioned=1 AND outcome IS NOT NULL") or 0
            st.markdown("**Progress toward WARM mode (collaborative filtering)**")
            st.progress(min(1.0, actioned / COLD_START_THRESHOLD),
                        text=f"{actioned} / {COLD_START_THRESHOLD} actioned outcomes")
