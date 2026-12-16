from html import escape

import streamlit as st


CLASS_COLORS = ["#20d9ff", "#a78bfa", "#f59e0b", "#fb5b72"]


def apply_theme():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

        :root {
            --sg-bg: #080d18;
            --sg-panel: #111a2a;
            --sg-panel-2: #151f32;
            --sg-line: rgba(149, 174, 211, .13);
            --sg-text: #e7eefb;
            --sg-muted: #93a2bb;
            --sg-cyan: #20d9ff;
            --sg-blue: #548bff;
            --sg-purple: #a78bfa;
            --sg-green: #35d69a;
            --sg-orange: #ffac58;
            --sg-red: #fb647c;
        }

        html, body, [class*="css"] {
            font-family: 'Manrope', sans-serif;
        }
        .stApp {
            background:
                radial-gradient(ellipse at 68% -12%, rgba(32, 113, 207, .14), transparent 35%),
                radial-gradient(ellipse at 8% 30%, rgba(84, 55, 145, .09), transparent 30%),
                var(--sg-bg);
            color: var(--sg-text);
        }
        [data-testid="stHeader"] { background: rgba(8, 13, 24, .72); }
        [data-testid="stSidebar"] {
            width: 280px !important;
            min-width: 280px !important;
            background: linear-gradient(180deg, #0d1524 0%, #0a101d 100%);
            border-right: 1px solid var(--sg-line);
        }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            border-radius: 10px;
            padding: .38rem .55rem;
            transition: background .2s ease, color .2s ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: rgba(84, 139, 255, .12);
            color: white;
        }
        [data-testid="stMain"] .block-container {
            max-width: 1500px;
            padding: 2rem 2.4rem 3rem;
        }
        h1, h2, h3 { letter-spacing: -.035em; }
        h1 {
            background: linear-gradient(100deg, #f5f8ff 12%, #62e2ff 58%, #9f8cff 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        p, label, [data-testid="stMarkdownContainer"] { color: var(--sg-text); }
        [data-testid="stCaptionContainer"], .stCaption { color: var(--sg-muted) !important; }
        [data-testid="stMetric"] {
            background: transparent;
        }
        [data-testid="stFileUploader"] section {
            background: rgba(17, 26, 42, .78);
            border: 1px dashed rgba(95, 155, 255, .48);
            border-radius: 16px;
        }
        [data-testid="stFileUploader"] section:hover {
            border-color: var(--sg-cyan);
        }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid var(--sg-line);
            border-radius: 12px;
            overflow: hidden;
        }
        .sg-brand {
            display: flex;
            align-items: center;
            gap: 12px;
            margin: 0 0 1.2rem;
        }
        .sg-logo {
            width: 42px;
            height: 42px;
            display: grid;
            place-items: center;
            border-radius: 13px;
            color: #05111c;
            font-size: 22px;
            font-weight: 900;
            background: linear-gradient(135deg, #20d9ff, #548bff 62%, #a78bfa);
            box-shadow: 0 8px 26px rgba(32, 217, 255, .2);
        }
        .sg-brand-name { color: #f1f6ff; font-weight: 800; font-size: 1.1rem; }
        .sg-brand-sub { color: #8fa0bb; font-size: .68rem; margin-top: 2px; }
        .sg-hero {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 18px;
            padding: 1.3rem 1.45rem;
            margin: .4rem 0 1.5rem;
            border: 1px solid rgba(85, 151, 255, .22);
            border-radius: 18px;
            background:
                linear-gradient(110deg, rgba(21, 43, 73, .88), rgba(17, 26, 42, .78) 62%, rgba(52, 33, 83, .55));
            box-shadow: 0 16px 42px rgba(0, 0, 0, .18);
        }
        .sg-hero > div:first-child { min-width: 0; flex: 1; }
        .sg-eyebrow {
            color: #74dfff;
            font: 500 .69rem 'DM Mono', monospace;
            letter-spacing: .14em;
            text-transform: uppercase;
        }
        .sg-hero-title {
            color: #f3f7ff;
            font-size: clamp(1.05rem, 1.35vw, 1.35rem);
            font-weight: 800;
            margin-top: 5px;
        }
        .sg-hero-sub { color: #9eacc2; font-size: .82rem; margin-top: 4px; }
        .sg-status {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 10px;
            color: #a8f3d9;
            background: rgba(39, 196, 137, .1);
            border: 1px solid rgba(53, 214, 154, .3);
            border-radius: 999px;
            font: 500 .62rem 'DM Mono', monospace;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .sg-status-dot {
            width: 7px; height: 7px; border-radius: 50%;
            background: #35d69a; box-shadow: 0 0 12px #35d69a;
        }
        .sg-status.warn {
            color: #ffd19a;
            background: rgba(255, 172, 88, .1);
            border-color: rgba(255, 172, 88, .3);
        }
        .sg-status.warn .sg-status-dot { background: #ffac58; box-shadow: 0 0 12px #ffac58; }
        .sg-status.error {
            color: #ffabb7;
            background: rgba(251, 100, 124, .1);
            border-color: rgba(251, 100, 124, .3);
        }
        .sg-status.error .sg-status-dot { background: #fb647c; box-shadow: 0 0 12px #fb647c; }
        .sg-kpi {
            position: relative;
            min-height: 126px;
            padding: 17px 18px 15px;
            overflow: hidden;
            border-radius: 15px;
            border: 1px solid var(--sg-line);
            background: linear-gradient(145deg, rgba(21, 31, 50, .96), rgba(14, 22, 36, .96));
            transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease;
        }
        .sg-kpi:hover {
            transform: translateY(-3px);
            border-color: rgba(110, 169, 255, .38);
            box-shadow: 0 14px 30px rgba(0, 0, 0, .22);
        }
        .sg-kpi:before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0; height: 2px;
            background: linear-gradient(90deg, var(--sg-accent), transparent 78%);
        }
        .sg-kpi-glow {
            position: absolute; width: 90px; height: 90px; right: -28px; top: -34px;
            border-radius: 50%; background: var(--sg-accent); opacity: .09; filter: blur(12px);
        }
        .sg-kpi-label {
            color: #9baac0;
            font-size: .73rem;
            font-weight: 600;
            white-space: nowrap;
        }
        .sg-kpi-value {
            color: #f0f5ff; font-size: 1.82rem; line-height: 1.2; font-weight: 800;
            margin-top: 12px; letter-spacing: -.045em;
        }
        .sg-kpi-note { color: #74839b; font-size: .66rem; margin-top: 5px; }
        .sg-section {
            display: flex; align-items: center; gap: 9px;
            margin: 1.2rem 0 .45rem;
            color: #e8effb; font-size: 1rem; font-weight: 750;
        }
        .sg-section-mark {
            width: 4px; height: 17px; border-radius: 4px;
            background: linear-gradient(180deg, #20d9ff, #7784ff);
        }
        .sg-section-note { color: #8392aa; font-size: .75rem; margin: 0 0 .8rem 13px; }
        .sg-panel {
            padding: 1rem 1.1rem;
            border: 1px solid var(--sg-line);
            border-radius: 15px;
            background: rgba(17, 26, 42, .78);
        }
        .sg-grade {
            display: inline-flex; align-items: center; gap: 9px;
            padding: 11px 16px; border-radius: 12px;
            font: 800 .92rem 'DM Mono', monospace; letter-spacing: .04em;
            border: 1px solid var(--sg-grade-border);
            color: var(--sg-grade-color); background: var(--sg-grade-bg);
        }
        .sg-mono { font-family: 'DM Mono', monospace; }
        .sg-rule {
            padding: 12px 14px; margin: 7px 0;
            background: rgba(21, 31, 50, .72);
            border: 1px solid var(--sg-line);
            border-radius: 11px;
            color: #c9d4e5; font-size: .82rem;
        }
        .sg-rule strong { color: #f3f7ff; }
        .sg-muted { color: #8d9cb3; font-size: .78rem; }
        .stButton > button {
            min-height: 2.75rem;
            color: #071321;
            font-weight: 800;
            border: 0;
            border-radius: 10px;
            background: linear-gradient(100deg, #20d9ff, #6ea2ff 72%, #a78bfa);
            transition: filter .2s ease, transform .2s ease, box-shadow .2s ease;
        }
        .stButton > button:hover {
            filter: brightness(1.09);
            transform: translateY(-1px);
            box-shadow: 0 8px 25px rgba(32, 160, 255, .2);
        }
        .stButton > button:disabled {
            color: #657187;
            background: #202a3a;
        }
        @media (max-width: 900px) {
            [data-testid="stMain"] .block-container { padding: 1.25rem 1.25rem 2rem; }
            .sg-hero { gap: 12px; padding: 1.1rem; }
        }
        @media (max-width: 680px) {
            .sg-hero { align-items: flex-start; flex-direction: column; }
            .sg-hero-title { font-size: 1.12rem; }
        }
        hr { border-color: var(--sg-line); }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand():
    st.sidebar.markdown(
        """
        <div class="sg-brand">
            <div class="sg-logo">S</div>
            <div>
                <div class="sg-brand-name">SteelGuard AI</div>
                <div class="sg-brand-sub">INDUSTRIAL VISION SYSTEMS</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header(model_status, status_kind="ok"):
    status_class = "" if status_kind == "ok" else f" {escape(status_kind)}"
    st.markdown(
        f"""
        <div class="sg-hero">
            <div>
                <div class="sg-eyebrow">Intelligent quality inspection</div>
                <div class="sg-hero-title">SteelGuard AI <span style="color:#7687a2;font-weight:500">/ Operations Console</span></div>
                <div class="sg-hero-sub">Intelligent Steel Strip Defect Detection &amp; Grading System</div>
            </div>
            <div class="sg-status{status_class}">
                <span class="sg-status-dot"></span>
                {escape(model_status)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title, note=None):
    st.markdown(
        f'<div class="sg-section"><span class="sg-section-mark"></span>{escape(title)}</div>',
        unsafe_allow_html=True,
    )
    if note:
        st.markdown(
            f'<div class="sg-section-note">{escape(note)}</div>',
            unsafe_allow_html=True,
        )


def kpi_card(title, value, note="", accent="#20d9ff"):
    st.markdown(
        f"""
        <div class="sg-kpi" style="--sg-accent:{escape(accent)}">
            <div class="sg-kpi-glow"></div>
            <div class="sg-kpi-label">{escape(str(title))}</div>
            <div class="sg-kpi-value">{escape(str(value))}</div>
            <div class="sg-kpi-note">{escape(str(note))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def recommendation_badge(decision):
    styles = {
        "SHIP": ("#35d69a", "rgba(53, 214, 154, .1)", "rgba(53, 214, 154, .35)"),
        "DOWNGRADE": ("#ffac58", "rgba(255, 172, 88, .1)", "rgba(255, 172, 88, .35)"),
        "REWORK": ("#fb647c", "rgba(251, 100, 124, .1)", "rgba(251, 100, 124, .35)"),
        "HUMAN_REVIEW": ("#a78bfa", "rgba(167, 139, 250, .1)", "rgba(167, 139, 250, .35)"),
    }
    color, background, border = styles.get(
        decision,
        ("#aab5c7", "rgba(170, 181, 199, .1)", "rgba(170, 181, 199, .3)"),
    )
    st.markdown(
        f"""
        <div class="sg-grade" style="--sg-grade-color:{color};--sg-grade-bg:{background};--sg-grade-border:{border}">
            <span>●</span>{escape(str(decision))}
        </div>
        """,
        unsafe_allow_html=True,
    )
