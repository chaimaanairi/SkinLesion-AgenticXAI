"""Presentation: a guided, offline walkthrough of the project.

Uses only saved artifacts: Stage 5 case packages and outputs, analysis tables,
images from data/raw, and Grad-CAM pictures exported once with
scripts/export_demo_assets.py. No model is loaded and no API is called.
"""

import altair as alt
import streamlit as st

from app.ui import artifacts as A
from app.ui import charts
from app.ui import components as C
from app.ui.theme import CLASS_NAMES, MUTED, TEAL, callout, cards, esc, pct, pill, raw

# Title slide text. Fill TITLE_EXTRA with the line you want under your name
# (for example a student number or the presentation date); leave "" to hide it.
TITLE = "An Explainable Agentic AI Framework for Skin Lesion Classification"
AUTHOR = "Chaimaa Nairi"
TITLE_EXTRA = ""
SUPERVISOR = "Prof. Dr. Gökhan Bilgin"
INSTITUTION = "Yıldız Technical University · Department of Computer Engineering"

SLIDES = ["Title", "The problem", "A real image", "The ensemble decides", "Where the models focus",
          "Similar cases", "Referral", "The agent explains", "B1 to B4", "What we measured", "Contribution, limits and future work"]

if "demo_step" not in st.session_state:
    st.session_state.demo_step = 0
    st.session_state.demo_jump = 0


def _go(delta=None):
    """Callbacks run before the rerun, so both keys can be updated safely."""
    if delta is None:
        st.session_state.demo_step = st.session_state.demo_jump
    else:
        st.session_state.demo_step = max(0, min(len(SLIDES) - 1, st.session_state.demo_step + delta))
        st.session_state.demo_jump = st.session_state.demo_step

curated = A.demo_cases()
ids = [c["id"] for c in curated]
cases = A.stage5_cases()
truth = dict(zip(cases["image_id"], cases["dx"])) if cases is not None else {}

with st.sidebar:
    st.markdown("#### Demo case")
    case_id = st.radio("Case for slides 3–8", ids,
                       format_func=lambda i: f"{next(c['role'] for c in curated if c['id'] == i)} · {i}",
                       label_visibility="collapsed")
    st.caption("All slides use saved research artifacts. No model or API call.")
    st.markdown("#### Jump to")
    st.selectbox("Slide", range(len(SLIDES)), format_func=lambda i: f"{i + 1}. {SLIDES[i]}",
                 key="demo_jump", on_change=_go, label_visibility="collapsed")

step = st.session_state.demo_step
case = next(c for c in curated if c["id"] == case_id)
pkg = A.package(case_id)
records = A.stage5_records()

# header + progress
raw(f'<div class="sx-kicker">Presentation · {step + 1} / {len(SLIDES)}</div>')
st.progress((step + 1) / len(SLIDES))
if step > 0:
    raw(f'<h1 class="sx-title" style="font-size:2.4rem;margin-top:6px">{esc(SLIDES[step])}</h1>')


def nav():
    st.markdown("")
    a, _, b = st.columns([1, 4, 1])
    a.button("← Previous", disabled=step == 0, use_container_width=True, on_click=_go, args=(-1,))
    b.button("Next →", disabled=step == len(SLIDES) - 1, type="primary", use_container_width=True,
             on_click=_go, args=(1,))


if step == 0:
    extra = f'<div style="font-size:1.15rem;color:{MUTED};margin-top:4px">{esc(TITLE_EXTRA)}</div>' if TITLE_EXTRA else ""
    raw(f'''<div style="text-align:center;padding:70px 20px 40px 20px">
<div style="font-size:0.95rem;color:{MUTED};letter-spacing:0.04em">{esc(INSTITUTION)}</div>
<h1 class="sx-title" style="font-size:2.9rem;max-width:52rem;margin:26px auto 0 auto">{esc(TITLE)}</h1>
<div style="width:70px;border-top:1px solid {MUTED};margin:34px auto"></div>
<div style="font-family:'Iowan Old Style',Charter,Georgia,serif;font-size:1.6rem">{esc(AUTHOR)}</div>
{extra}
<div style="font-size:1.05rem;color:{MUTED};margin-top:26px">Supervisor</div>
<div style="font-family:'Iowan Old Style',Charter,Georgia,serif;font-size:1.3rem">{esc(SUPERVISOR)}</div>
</div>''')

elif step == 1:
    raw('<div class="sx-sub">Skin cancer is diagnosed largely by eye. Seven lesion types look alike, the dangerous '
        'ones are rare, and a wrong "benign" costs far more than an unnecessary referral. A classifier alone gives '
        'a label and a number; a clinician needs to know why, and how far to trust it.</div>')
    dist = A.class_distribution()
    if dist is not None:
        d = dist.copy()
        d["name"] = d["diagnosis"].map(CLASS_NAMES)
        ch = alt.Chart(d).mark_bar(cornerRadiusEnd=4, height=20, color=TEAL).encode(
            y=alt.Y("name:N", sort="-x", title=None), x=alt.X("image_count:Q", title="Images in HAM10000"),
            tooltip=["name", "image_count", "percentage"])
        txt = ch.mark_text(align="left", dx=6, color="#1F2430").encode(text=alt.Text("percentage:Q", format=".1f"))
        st.altair_chart(C._chart_theme((ch + txt).properties(height=260, title="Class imbalance (% of 10,015 images)")),
                        use_container_width=True)
    callout("Research question: can an agent turn the outputs of a classifier ensemble into explanations whose "
            "every claim is traceable to a source, and does verification make those explanations better?", "teal")

elif step == 2:
    left, right = st.columns([1.1, 1])
    with left:
        C.section_image(A.image_path(case_id), f"{case_id} · HAM10000 test set")
    with right:
        raw(f'<div style="margin-top:10px">{pill(case["role"], "teal")}</div>')
        raw(f'<div class="sx-sub" style="font-size:1.05rem">{esc(case["why"])}</div>')
        raw(f'<div class="sx-note" style="margin-top:12px">Dataset label: <b>{esc(CLASS_NAMES.get(truth.get(case_id), "?"))}</b>. '
            'The language model will never see this image, only numbers derived from it.</div>')

elif step == 3:
    C.decision_header(pkg, truth.get(case_id))
    left, right = st.columns([1.2, 1])
    with left:
        C.probability_chart(pkg["probabilities"], pkg["decision"]["class"])
    with right:
        st.markdown("**Five members vote**")
        C.votes_strip(pkg["member_votes"], pkg["decision"]["class"])
        raw('<div class="sx-note" style="margin-top:10px">The decision comes from the averaged calibrated '
            'probabilities, not from a majority vote. Agreement is shown because disagreement is itself a signal.</div>')

elif step == 4:
    asset = A.demo_asset(case_id)
    if asset:
        st.image(asset, use_container_width=True)
    else:
        st.info("Grad-CAM picture not exported yet. Run scripts/export_demo_assets.py once on the Mac with the models.")
    C.gradcam_summary(pkg["gradcam"])

elif step == 5:
    C.similar_gallery(pkg)

elif step == 6:
    left, right = st.columns([1, 1.3])
    with left:
        raw(f'<div class="sx-card accent"><div class="lbl">Classification</div><div class="val" style="font-size:1.4rem">'
            f'{esc(pkg["decision"]["name"])}</div><div class="note">confidence {pkg["confidence"]:.3f}</div></div>')
        raw('<div class="sx-note" style="margin-top:10px">A prediction and a referral are different things. The '
            'referral comes from four fixed rules, frozen on development data before any test image was used. The '
            'language model must report it and cannot change it.</div>')
    with right:
        C.referral_pathway(pkg)

elif step == 7:
    rec = records.get((case_id, "b4"))
    if rec:
        final = rec["agent"]["final"]
        raw(f"<p style='font-size:1.1rem'><b>{esc(final['summary'])}</b></p>")
        for i, c in enumerate(final["claims"], 1):
            C.claim_card(c["text"], c, [], "ok", i)
        raw(f'<div class="sx-note"><i>Uncertainty:</i> {esc(final.get("uncertainty", ""))}</div>')
        with st.expander("Evidence trace"):
            C.evidence_trace(final["claims"], pkg)
        raw('<div class="sx-note" style="margin-top:8px">Saved B4 output of the Stage 5 run (Claude Sonnet 5.5). Each '
            'grey tag is a fact or evidence statement the claim cites.</div>')

elif step == 8:
    rep = next((c["id"] for c in curated if "repair" in c["role"].lower()), case_id)
    b1 = records.get((case_id, "b1"))
    b4 = records.get((case_id, "b4"))
    left, right = st.columns(2)
    with left:
        st.markdown(f"**B1 · case facts only** ({case_id})")
        if b1:
            for i, c in enumerate(b1["output"]["claims"][:5], 1):
                C.claim_card(c["text"], {"kind": c.get("kind")}, [pill("no citation", "muted")], "", i)
    with right:
        st.markdown(f"**B4 · full agent** ({case_id})")
        if b4:
            for i, c in enumerate(b4["agent"]["final"]["claims"][:5], 1):
                C.claim_card(c["text"], c, [], "ok", i)
    r = records.get((rep, "b4"))
    if r:
        st.markdown(f"**Verification and repair in action** ({rep})")
        draft = records.get((rep, "b3"))["output"]["claims"]
        for x in r["agent"]["rejected_round0"]:
            C.claim_card(draft[x["claim"] - 1]["text"], draft[x["claim"] - 1],
                         [pill("rejected in draft: " + "; ".join(x["reasons"]), "red")], "rej", x["claim"])
        for x in r["agent"]["removed"]:
            C.claim_card(x["text"], None, [pill("still rejected after repair → removed", "red")], "removed")

elif step == 9:
    t7, t10, t8 = (A.analysis_table(n) for n in ("t7_judge.csv", "t10_judge_differences.csv", "t8_judge.csv"))
    a, b = st.columns(2)
    if t7 is not None:
        with a:
            charts.judge_rates(t7, 280)
    if t10 is not None:
        with b:
            charts.judge_differences(t10, 280)
    if t8 is not None:
        r = t8.iloc[0]
        cards([
            {"label": "Grounding works", "value": "B1 → B2", "note": "Evidence and citations raise judge-supported claims; "
             "the only difference whose interval excludes zero.", "tone": "accent"},
            {"label": "No measurable gain", "value": "B2 → B3 → B4", "note": "Evidence selection and verify-and-repair: "
             "intervals contain zero.", "tone": "warn"},
            {"label": "Verifier recall", "value": pct(r["recall_unsupported"]), "note": f"Precision of rejections "
             f"{pct(r['precision_rejects'])}. NLI misses added interpretations.", "tone": "warn"},
        ], columns=3)
    raw('<div class="sx-note" style="margin-top:8px">LLM-judge (Claude Opus 5.5) labels on 150 sampled claims, '
        'weighted.</div>')

elif step == 10:
    a, b = st.columns(2)
    with a:
        st.markdown("#### Contribution")
        st.markdown("- A frozen five-model ensemble with calibrated probabilities and a melanoma threshold\n"
                    "- Deterministic, auditable referral rules fixed before testing\n"
                    "- An agent that writes claim-level cited explanations from structured outputs only\n"
                    "- A controlled comparison of grounding, evidence selection and verify-and-repair\n"
                    "- An honest negative result: NLI verification does not reliably catch unsupported claims")
    with b:
        st.markdown("#### Limits")
        st.markdown("- Research prototype, not a medical device\n- Claim labels come from an LLM judge\n"
                    "- 30–40 judged claims per system\n"
                    "- HAM10000 and ISIC 2018 dermoscopy only")
    callout("Future work: multimodal data (MILK10k: paired clinical and dermoscopic images with metadata), the "
            "PanDerm dermatology foundation model, Mamba-based vision models, a stronger claim verifier, and "
            "evaluation across skin tones.", "teal")

nav()
