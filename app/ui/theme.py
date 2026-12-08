"""Visual identity of the research showcase: palette, CSS and small HTML helpers.

Everything here is presentation only. No function reads model outputs or
results; those come from app/ui/artifacts.py or the live pipeline.
"""

import html

import streamlit as st

NAVY = "#F7F3EA"
PANEL = "#FFFDF8"
PANEL_2 = "#EFE9DC"
BORDER = "#D9D0BE"
TEXT = "#1F2430"
MUTED = "#6B6558"
TEAL = "#2F5A3E"
CYAN = "#2E4A7A"
AMBER = "#8A6420"
RED = "#8C3A32"
GREEN = "#3E6B45"
VIOLET = "#5B4A86"

CLASS_NAMES = {
    "akiec": "actinic keratosis / intraepithelial carcinoma",
    "bcc": "basal cell carcinoma",
    "bkl": "benign keratosis",
    "df": "dermatofibroma",
    "mel": "melanoma",
    "nv": "melanocytic nevus",
    "vasc": "vascular lesion",
}
CLASSES = list(CLASS_NAMES)
MALIGNANT = {"mel", "bcc", "akiec"}
MEMBER_NAMES = {
    "densenet201": "DenseNet201",
    "swinv2": "Swin V2",
    "vit": "ViT",
    "vit_hybrid": "ViT-hybrid",
    "xception": "Xception",
    "inceptionv3": "InceptionV3",
    "dinov2": "DINOv2",
}
SYSTEM_NAMES = {
    "b1": "B1 · Case facts only",
    "b2": "B2 · Full evidence bank",
    "b3": "B3 · Selected evidence",
    "b4": "B4 · Full agent",
}

_CSS = f"""
<style>
:root {{
  --navy:{NAVY}; --panel:{PANEL}; --panel2:{PANEL_2}; --border:{BORDER};
  --text:{TEXT}; --muted:{MUTED}; --teal:{TEAL}; --cyan:{CYAN};
  --amber:{AMBER}; --red:{RED}; --green:{GREEN}; --violet:{VIOLET};
}}
html, body, [class*="css"] {{
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", Arial, sans-serif;
}}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }}
h1, h2, h3 {{ font-family: "Iowan Old Style", "Charter", Georgia, serif; font-weight: 500; letter-spacing: -0.005em; }}
button[kind="primary"], button[data-testid="stBaseButton-primary"] {{ background: var(--text); color: var(--navy); border: 1px solid var(--text); }}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {{ background: #343A48; color: var(--navy); border-color: #343A48; }}
button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {{ border: 1px solid var(--teal); color: var(--teal); background: transparent; }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background: var(--text); }}
[data-testid="stSidebarNav"] a[aria-current="page"] span {{ color: var(--navy) !important; }}
section[data-testid="stSidebar"] {{ background: #EFE9DC; border-right: 1px solid var(--border); }}
div[data-testid="stExpander"] details {{ border: 1px solid var(--border); border-radius: 10px; background: var(--panel); }}
div[data-testid="stMetric"] {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px 8px 0 0; padding: 8px 14px; }}

.sx-hero {{ padding: 28px 0 8px 0; }}
.sx-kicker {{ color: var(--muted); font-size: 0.82rem; letter-spacing: 0.02em; margin-bottom: 6px; }}
.sx-title {{ font-family: "Iowan Old Style", "Charter", Georgia, serif; font-size: 3.0rem; line-height: 1.08; font-weight: 500; color: var(--text); margin: 0; }}
.sx-title span {{ color: inherit; }}
.sx-sub {{ color: var(--muted); font-size: 1.15rem; line-height: 1.55; max-width: 60rem; margin-top: 12px; }}
.sx-section {{ margin: 34px 0 14px 0; padding-top: 18px; border-top: 1px solid var(--border); }}
.sx-section h2 {{ font-family: "Iowan Old Style", "Charter", Georgia, serif; font-weight: 500; font-size: 1.6rem; margin: 2px 0 6px 0; }}
.sx-section p {{ color: var(--muted); margin: 0; max-width: 62rem; line-height: 1.55; }}
.sx-num {{ color: var(--muted); font-family: Inter, -apple-system, sans-serif; font-size: 0.95rem; font-variant-numeric: tabular-nums; margin-right: 12px; }}

.sx-grid {{ display: grid; gap: 12px; }}
.sx-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }}
.sx-card .lbl {{ color: var(--muted); font-size: 0.82rem; }}
.sx-card .val {{ font-size: 1.9rem; font-weight: 500; color: var(--text); font-variant-numeric: tabular-nums; margin-top: 4px; }}
.sx-card .note {{ color: var(--muted); font-size: 0.82rem; line-height: 1.4; margin-top: 6px; }}
.sx-card.accent {{ border-left: 3px solid var(--teal); }}
.sx-card.warn {{ border-left: 3px solid var(--amber); }}

.sx-pill {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 500; border: 1px solid; margin-right: 6px; white-space: nowrap; }}
.sx-pill.teal {{ color: var(--teal); border-color: rgba(47,90,62,.45); background: rgba(47,90,62,.10); }}
.sx-pill.red {{ color: var(--red); border-color: rgba(140,58,50,.45); background: rgba(140,58,50,.10); }}
.sx-pill.amber {{ color: var(--amber); border-color: rgba(138,100,32,.45); background: rgba(138,100,32,.10); }}
.sx-pill.green {{ color: var(--green); border-color: rgba(62,107,69,.45); background: rgba(62,107,69,.10); }}
.sx-pill.muted {{ color: var(--muted); border-color: var(--border); background: transparent; }}
.sx-pill.violet {{ color: var(--violet); border-color: rgba(91,74,134,.45); background: rgba(91,74,134,.10); }}

.sx-journey {{ display: flex; align-items: stretch; gap: 0; flex-wrap: wrap; margin: 18px 0 6px 0; }}
.sx-step {{ flex: 1 1 140px; background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; min-width: 140px; }}
.sx-step .n {{ color: var(--muted); font-size: 0.75rem; }}
.sx-step .t {{ font-weight: 500; margin-top: 2px; }}
.sx-step .d {{ color: var(--muted); font-size: 0.8rem; margin-top: 4px; line-height: 1.35; }}
.sx-step.on {{ border-color: var(--teal); box-shadow: 0 0 0 1px var(--teal) inset; }}
.sx-arrow {{ align-self: center; color: var(--muted); padding: 0 6px; font-size: 1.1rem; }}

.sx-votes {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; }}
.sx-vote {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px; text-align: center; }}
.sx-vote .m {{ color: var(--muted); font-size: 0.78rem; }}
.sx-vote .v {{ font-weight: 500; font-size: 1.05rem; margin-top: 2px; }}
.sx-vote.agree {{ border-color: rgba(47,90,62,.55); }}
.sx-vote.agree .v {{ color: var(--teal); }}
.sx-vote.dis {{ border-color: rgba(138,100,32,.6); }}
.sx-vote.dis .v {{ color: var(--amber); }}

.sx-rules {{ display: grid; gap: 8px; }}
.sx-rule {{ display: grid; grid-template-columns: 92px 1fr; gap: 10px; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; }}
.sx-rule .id {{ font-weight: 500; font-variant-numeric: tabular-nums; }}
.sx-rule.fired {{ border-left: 2px solid var(--red); }}
.sx-rule.quiet {{ opacity: .72; }}
.sx-rule .why {{ color: var(--muted); font-size: 0.86rem; }}
.sx-outcome {{ border-radius: 10px; padding: 14px 18px; font-weight: 500; margin-top: 10px; }}
.sx-outcome.refer {{ background: rgba(140,58,50,.10); border: 1px solid rgba(140,58,50,.5); color: #7A2E2E; }}
.sx-outcome.none {{ background: rgba(62,107,69,.10); border: 1px solid rgba(62,107,69,.45); color: #2F5A3E; }}
.sx-outcome small {{ display: block; color: var(--muted); font-weight: 400; margin-top: 4px; }}

.sx-claim {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; margin-bottom: 8px; }}
.sx-claim.rej {{ border-left: 3px solid var(--red); }}
.sx-claim.ok {{ border-left: 3px solid var(--teal); }}
.sx-claim.removed {{ border-left: 3px solid var(--red); opacity: .75; }}
.sx-claim.removed .tx {{ text-decoration: line-through; }}
.sx-claim .tx {{ line-height: 1.5; }}
.sx-claim .meta {{ margin-top: 6px; font-size: 0.8rem; color: var(--muted); }}
.sx-claim code {{ font-size: 0.75rem; background: var(--panel2); color: var(--cyan); padding: 1px 5px; border-radius: 4px; }}

.sx-legend {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
.sx-legend .sx-card .t {{ font-weight: 500; margin-bottom: 4px; }}
.sx-legend .sx-card .d {{ color: var(--muted); font-size: 0.84rem; line-height: 1.4; }}

.sx-note {{ color: var(--muted); font-size: 0.86rem; line-height: 1.5; }}
.sx-callout {{ background: rgba(138,100,32,.09); border: 1px solid rgba(138,100,32,.35); border-radius: 12px; padding: 12px 16px; color: #6B4E16; line-height: 1.5; }}
.sx-callout.teal {{ background: rgba(47,90,62,.08); border-color: rgba(47,90,62,.35); color: #24452F; }}
.sx-foot {{ color: var(--muted); font-size: 0.78rem; border-top: 1px solid var(--border); margin-top: 40px; padding-top: 12px; }}
@media (max-width: 900px) {{
  .sx-title {{ font-size: 2.1rem; }}
  .sx-votes {{ grid-template-columns: repeat(2, 1fr); }}
  .sx-legend {{ grid-template-columns: repeat(2, 1fr); }}
}}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text))


def raw(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def hero(kicker: str, title_html: str, subtitle: str) -> None:
    k = f'<div class="sx-kicker">{esc(kicker)}</div>' if kicker else ""
    raw(f'<div class="sx-hero">{k}'
        f'<h1 class="sx-title">{title_html}</h1>'
        f'<div class="sx-sub">{esc(subtitle)}</div></div>')


def section(title: str, lead: str = "", number: str | None = None) -> None:
    num = f'<span class="sx-num">{esc(number)}</span>' if number else ""
    lead_html = f"<p>{esc(lead)}</p>" if lead else ""
    raw(f'<div class="sx-section"><h2>{num}{esc(title)}</h2>{lead_html}</div>')


def pill(text: str, tone: str = "muted") -> str:
    return f'<span class="sx-pill {tone}">{esc(text)}</span>'


def cards(items: list[dict], columns: int = 4) -> None:
    """items: dicts with label, value, note (optional), tone ('accent'|'warn'|'')."""
    body = "".join(
        f'<div class="sx-card {i.get("tone", "")}"><div class="lbl">{esc(i["label"])}</div>'
        f'<div class="val">{esc(i["value"])}</div>'
        + (f'<div class="note">{esc(i["note"])}</div>' if i.get("note") else "")
        + "</div>"
        for i in items
    )
    raw(f'<div class="sx-grid" style="grid-template-columns: repeat({columns}, minmax(0,1fr));">{body}</div>')


def callout(text: str, tone: str = "") -> None:
    raw(f'<div class="sx-callout {tone}">{text}</div>')


def footer() -> None:
    raw('<div class="sx-foot">SkinLesion-AgenticXAI · Chaimaa Nairi · M.Sc. thesis, Yıldız Technical '
        'University, Computer Engineering · Supervisor: Prof. Dr. Gökhan Bilgin · Research prototype, '
        'not a medical device and not a diagnosis.</div>')


def pct(x, digits: int = 1) -> str:
    return f"{100 * float(x):.{digits}f}%"
