"""Presentation layer for the dashboard: palette, CSS, hero cards, chart/table styling."""

import altair as alt
import streamlit as st

NAVY, TEAL = "#0B2447", "#0E8388"

ACTION_COLORS = {
    '📞 Human call': '#E8A33D', '🤖 Bot call': '#3B82C4',
    '💬 SMS': '#2E9E6B', '⊘ Leave out': '#9AA5B1',
}
SEGMENT_COLORS = {
    'Priority Recovery — Human': '#C0392B', 'Priority Recovery — Bot': '#E8A33D',
    'Dispute Resolution': '#8E44AD', 'Escalation Track': '#D35400',
    'Forbearance / Plan': '#2E9E6B', 'Self-Cure': '#3B82C4',
    'Watch / Nurture': '#5D6D7E', 'Write-Off Review': '#9AA5B1',
}

_CSS = """
<style>
  .block-container {padding-top: 2.2rem;}
  .mind-header {background: linear-gradient(95deg,#0B2447 0%,#0E8388 100%);
    padding:18px 26px; border-radius:12px; color:#fff; margin-bottom:6px;}
  .mind-header h1 {margin:0; font-size:1.55rem; color:#fff; font-weight:700;}
  .mind-header p {margin:5px 0 0; opacity:.85; font-size:.9rem;}
  .kpi-row {display:flex; gap:14px; margin:16px 0 4px;}
  .kpi {flex:1; background:#fff; border:1px solid #E6ECF2; border-left:5px solid #0E8388;
    border-radius:10px; padding:13px 16px; box-shadow:0 1px 3px rgba(11,36,71,.06);}
  .kpi .lbl {font-size:.72rem; color:#5D6D7E; text-transform:uppercase; letter-spacing:.04em;}
  .kpi .val {font-size:1.65rem; font-weight:700; color:#0B2447; line-height:1.25;}
  .kpi .sub {font-size:.78rem; color:#5D6D7E;}
  .stTabs [data-baseweb="tab"] {font-weight:600;}
</style>
"""


def inject_css():
    st.markdown(_CSS, unsafe_allow_html=True)


def action_label(channel, agent) -> str:
    """
    Robust action label. Avoids a None-vs-NaN gotcha: pandas stores agent=None
    (SMS / leave-out) rows as NaN, so a tuple lookup keyed on None silently misses
    and leaves the raw channel name — which then has no colour and breaks the KPI count.
    """
    if channel == 'SMS':
        return '💬 SMS'
    if channel == 'NONE':
        return '⊘ Leave out'
    if channel == 'VOICE':
        return '📞 Human call' if agent == 'HUMAN' else '🤖 Bot call'
    return str(channel)


def hero_cards(cards):
    """cards: list of (label, value, sub, accent_hex)."""
    html = '<div class="kpi-row">'
    for lbl, val, sub, color in cards:
        html += (f'<div class="kpi" style="border-left-color:{color}">'
                 f'<div class="lbl">{lbl}</div><div class="val">{val}</div>'
                 f'<div class="sub">{sub or ""}</div></div>')
    st.markdown(html + '</div>', unsafe_allow_html=True)


def scale(mapping):
    """Altair colour scale from a {label: hex} mapping."""
    return alt.Scale(domain=list(mapping), range=list(mapping.values()))


def style_table(df, action_col=None, segment_col=None):
    """Tint the Action / Segment cells with their brand colour."""
    sty = df.style
    if action_col and action_col in df.columns:
        sty = sty.map(lambda v: f'background-color:{ACTION_COLORS.get(v, "#FFFFFF")}22;'
                      'font-weight:600' if v in ACTION_COLORS else '', subset=[action_col])
    if segment_col and segment_col in df.columns:
        sty = sty.map(lambda v: f'background-color:{SEGMENT_COLORS.get(v, "#FFFFFF")}22;'
                      'font-weight:600' if v in SEGMENT_COLORS else '', subset=[segment_col])
    return sty


def empty_hint(msg: str):
    st.info(msg, icon="💡")
