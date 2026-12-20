"""Visual design of the app: one place for colours, type and component styles.

Palette: a cool off-white page, white cards with thin borders, one steel-blue accent, and colour only where it carries meaning
(green = ship, amber = iterate, grey = cannot tell, red = do not trust).  No gradients, glows or dark panels.
"""
import streamlit as st

FONTS = ("@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&"
         "family=Source+Serif+4:opsz,wght@8..60,500;8..60,600;8..60,700&display=swap');")

CSS = FONTS + """
:root {
  --bg: #F5F7FB; --card: #FFFFFF; --line: #B4C0D3; --line-soft: #D3DCE9;
  --ink: #1E293B; --ink-strong: #0F2747; --muted: #64748B;
  --accent: #2F5D9E; --accent-soft: #E2EBF7; --accent-faint: #F0F5FB;
  --side: #E8EDF5; --shadow: 0 1px 2px rgba(15, 39, 71, .08), 0 6px 16px rgba(15, 39, 71, .07);
  --serif: 'Source Serif 4', Georgia, 'Times New Roman', serif;
  --sans: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}
html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] { background: var(--bg); color: var(--ink); font-family: var(--sans); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMain"] .block-container { max-width: 1180px; padding-top: 2.4rem; padding-bottom: 4rem; }

/* ---------------------------------------------------------------- type */
h1, h2, h3, [data-testid="stSidebar"] h1 { font-family: var(--serif); color: var(--ink-strong); letter-spacing: -.01em; font-weight: 600; }
[data-testid="stMain"] h1 { font-size: 2.45rem; line-height: 1.15; padding-bottom: .4rem; }
[data-testid="stMain"] h2 { font-size: 1.6rem; margin-top: 1.2rem; }
[data-testid="stMain"] h3 { font-size: 1.3rem; }
h5, h6 { font-family: var(--sans); color: var(--ink-strong); font-weight: 600; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--muted); }
a { color: var(--accent); }

/* ---------------------------------------------------------------- navigation panel: one card per group */
section[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child { background: var(--side); }
section[data-testid="stSidebar"] { width: clamp(15.5rem, 19vw, 19rem) !important; min-width: clamp(15.5rem, 19vw, 19rem) !important; }
section[data-testid="stSidebar"] > div:first-child { width: clamp(15.5rem, 19vw, 19rem) !important; }
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 1.2rem; }
[data-testid="stSidebar"] h1 { font-size: 1.45rem; line-height: 1.22; margin: 0 0 .1rem .2rem; padding: 0; }
/* Streamlit gives every markdown block margin-bottom: -1rem. For these custom HTML blocks that shrinks their layout box, so the next button
   starts too early and overlaps the label. Cancel it for the sidebar blocks (labels, tag line, note). */
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]:has(> div[class^="gep-"]) { margin-bottom: 0 !important; }
.gep-tag { color: var(--muted); font-size: .82rem; margin: 0 0 0 .25rem; }
/* Streamlit 1.68: a bordered container is a stVerticalBlock directly inside a stLayoutWrapper. */
[data-testid="stSidebar"] [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {
  background: var(--card); border: 1.5px solid var(--line); border-radius: 14px; box-shadow: var(--shadow); padding: .35rem .35rem .45rem .35rem; gap: .12rem; }
.gep-group { color: var(--muted); font-size: .7rem; font-weight: 700; letter-spacing: .09em; line-height: 1.3; margin: .3rem 0 .35rem .55rem; }
[data-testid="stSidebar"] .stButton button { justify-content: flex-start; text-align: left; width: 100%; min-height: 0; padding: .38rem .7rem;
  border: none; border-radius: 9px; background: transparent; color: #334155; box-shadow: none; }
[data-testid="stSidebar"] .stButton button > div, [data-testid="stSidebar"] .stButton button span { justify-content: flex-start; width: 100%; }
[data-testid="stSidebar"] .stButton button [data-testid="stMarkdownContainer"] { text-align: left; width: 100%; }
[data-testid="stSidebar"] .stButton button p { font-size: .95rem; text-align: left; font-weight: 500; }
[data-testid="stSidebar"] .stButton button:hover { background: var(--accent-faint); color: var(--accent); }
[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] { background: #D6E3F6; color: var(--accent); box-shadow: inset 3px 0 0 var(--accent); }
[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"]:hover { background: #CCDCF2; }
[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] p { font-weight: 700; }
.gep-note { color: var(--muted); font-size: .8rem; line-height: 1.45; padding: .2rem .35rem; }

/* ---------------------------------------------------------------- cards, charts, expanders */
[data-testid="stMain"] [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] { background: var(--card); border: 1.5px solid var(--line); border-radius: 14px; box-shadow: var(--shadow); }
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 0;
  box-shadow: var(--shadow); box-sizing: border-box; overflow: hidden; max-width: 100%; }
[data-testid="stExpander"] { background: var(--card); border: 1px solid var(--line); border-radius: 12px; box-shadow: none; }
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] [data-testid="stExpander"] { background: var(--accent-faint); border-color: var(--line-soft); }
[data-testid="stExpander"] summary { color: var(--ink-strong); font-weight: 500; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
[data-testid="stImage"] img { border-radius: 12px; border: 1px solid var(--line); background: #fff; }
[data-testid="stCode"], [data-testid="stCodeBlock"] { border: 1px solid var(--line); border-radius: 12px; }
hr { border-color: var(--line); }

/* ---------------------------------------------------------------- inputs, buttons, tabs */
[data-testid="stMain"] .stButton button, [data-testid="stMain"] [data-testid="stLinkButton"] a {
  background: var(--card); color: var(--accent); border: 1px solid var(--line); border-radius: 10px; font-weight: 600; box-shadow: none; }
[data-testid="stMain"] .stButton button:hover, [data-testid="stMain"] [data-testid="stLinkButton"] a:hover { background: var(--accent-faint); border-color: var(--accent); color: var(--accent); }
[data-testid="stMain"] .stButton button:disabled { color: #94A3B8; background: #F1F4F9; }
[data-testid="stMain"] [data-testid="stBaseButton-primary"] { background: var(--accent); color: #fff; border-color: var(--accent); }
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"], [data-baseweb="textarea"] textarea {
  background-color: #FFFFFF !important; border-color: var(--line) !important; border-radius: 10px; }
[data-baseweb="tag"] { border-radius: 8px; }
[data-baseweb="tab-list"] { gap: .4rem; border-bottom: 1px solid var(--line); }
[data-baseweb="tab"] { font-weight: 500; color: var(--muted); }
[data-baseweb="tab"][aria-selected="true"] { color: var(--accent); font-weight: 600; }
[data-baseweb="tab-highlight"] { background-color: var(--accent); }
[data-testid="stAlert"] { border-radius: 12px; }

/* ---------------------------------------------------------------- metrics */
[data-testid="stMetricLabel"] { color: var(--muted); font-size: .85rem; }
[data-testid="stMetricValue"] { font-size: 1.7rem; color: var(--ink-strong); font-weight: 600; }
[data-testid="stMetricValue"] > div { white-space: normal !important; overflow: visible !important; text-overflow: clip !important; line-height: 1.2; }

/* ---------------------------------------------------------------- overview */
.gep-lead { font-size: 1.12rem; line-height: 1.6; color: var(--ink); background: var(--accent-soft); border-left: 4px solid var(--accent);
  border-radius: 12px; padding: 1rem 1.25rem; margin: .3rem 0 .8rem 0; }
.gep-chips { display: flex; flex-wrap: wrap; gap: .4rem; margin: .2rem 0 1.2rem 0; align-items: center; }
.gep-chip { background: var(--card); border: 1px solid var(--line); color: #334155; border-radius: 999px; padding: .18rem .7rem; font-size: .8rem; font-weight: 500; }
.gep-chip.fact { background: var(--accent-faint); color: var(--accent); border-color: #A9BEDF; font-weight: 600; }
[data-testid="stHorizontalBlock"]:has(.gep-card) { align-items: stretch; }
[data-testid="stHorizontalBlock"]:has(.gep-card) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"],
[data-testid="stHorizontalBlock"]:has(.gep-card) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] { height: 100%; }
[data-testid="stHorizontalBlock"]:has(.gep-card) [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] { height: 100%; display: flex; flex-direction: column; }
[data-testid="stHorizontalBlock"]:has(.gep-card) [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:last-child { margin-top: auto; }
[data-testid="stHorizontalBlock"]:has(.gep-card) [data-testid="stMetric"] { min-height: 5.9rem; }

/* Analyze page decision cards: long numbers such as "+71.9% to +165.0%" must fit their column, not run into the next one. */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .gep-decision) [data-testid="stMetricValue"],
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .gep-decision) [data-testid="stMetricValue"] * {
  font-size: clamp(1rem, 1.55vw, 1.6rem); white-space: normal !important; overflow-wrap: anywhere; line-height: 1.2; }
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .gep-decision) [data-testid="stMetricLabel"] { font-size: .8rem; }
"""


def apply() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
