"""Reusable views of one case and of claims, shared by the live Case Explorer,
the Agentic Lab and the Presentation, so the same object always looks the same."""

import altair as alt
import pandas as pd
import streamlit as st

from app.ui import artifacts as A
from app.ui.theme import (
    AMBER, BORDER, CLASS_NAMES, CLASSES, CYAN, MALIGNANT, MEMBER_NAMES, MUTED, PANEL,
    RED, TEAL, TEXT, esc, pill, raw,
)

RULE_TEXT = {
    "R1_malignant": ("R1 · Malignant class",
                     "Decision is melanoma, basal cell carcinoma or actinic keratosis / intraepithelial carcinoma."),
    "R2_escalation": ("R2 · Melanoma vote",
                      "At least one of the five members votes melanoma, but the decision is not melanoma."),
    "R3_uncertain": ("R3 · Low confidence",
                     "Ensemble confidence is below the frozen threshold (0.75)."),
    "R4_nevus": ("R4 · Unanimous nevus, low confidence",
                 "All five vote nevus, but confidence is below the frozen nevus threshold (0.92)."),
}


def _chart_theme(chart):
    return (chart.configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=BORDER, domainColor=BORDER,
                            tickColor=BORDER, labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor=MUTED, titleColor=MUTED)
            .configure(background="transparent"))


def probability_chart(probabilities: dict, decision: str, mel_threshold: float = 0.24):
    df = pd.DataFrame({
        "class": CLASSES,
        "name": [CLASS_NAMES[c] for c in CLASSES],
        "p": [float(probabilities.get(c, 0)) for c in CLASSES],
    })
    df["role"] = ["Decision" if c == decision else ("Malignant class" if c in MALIGNANT else "Other")
                  for c in df["class"]]
    color = alt.Scale(domain=["Decision", "Malignant class", "Other"], range=[TEAL, "#C79A92", "#B9AE99"])
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=18).encode(
        y=alt.Y("class:N", sort=CLASSES, title=None),
        x=alt.X("p:Q", scale=alt.Scale(domain=[0, 1]), title="Ensemble probability"),
        color=alt.Color("role:N", scale=color, legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("name:N", title="Class"), alt.Tooltip("p:Q", title="Probability", format=".4f")],
    )
    labels = alt.Chart(df).mark_text(align="left", dx=6, color=TEXT, fontSize=12).encode(
        y=alt.Y("class:N", sort=CLASSES), x="p:Q", text=alt.Text("p:Q", format=".3f"))
    mel = alt.Chart(pd.DataFrame({"class": ["mel"], "t": [mel_threshold]})).mark_tick(
        color=AMBER, thickness=2, size=26).encode(y=alt.Y("class:N", sort=CLASSES), x="t:Q",
                                                   tooltip=[alt.Tooltip("t:Q", title="Melanoma threshold")])
    st.altair_chart(_chart_theme((bars + labels + mel).properties(height=260)), use_container_width=True)
    raw('<div class="sx-note">Amber tick: melanoma is assigned whenever its probability reaches 0.24, even if '
        'another class is higher. A probability is the ensemble\'s calibrated score, not a clinically '
        'validated certainty.</div>')


def votes_strip(member_votes: dict, decision: str) -> None:
    cells = []
    for m, v in member_votes.items():
        cls = "agree" if v == decision else "dis"
        cells.append(f'<div class="sx-vote {cls}"><div class="m">{esc(MEMBER_NAMES.get(m, m))}</div>'
                     f'<div class="v">{esc(v)}</div></div>')
    agree = sum(v == decision for v in member_votes.values())
    raw(f'<div class="sx-votes">{"".join(cells)}</div>')
    tone = "teal" if agree == len(member_votes) else "amber"
    raw(f'<div style="margin-top:8px">{pill(f"{agree} of {len(member_votes)} members agree with the decision", tone)}'
        + (pill("disagreement", "amber") if agree < len(member_votes) else "") + "</div>")


def referral_pathway(pkg: dict) -> None:
    rows = []
    for r in pkg["referral"]["rules"]:
        title, desc = RULE_TEXT.get(r["rule"], (r["rule"], ""))
        state = "fired" if r["fired"] else "quiet"
        badge = pill("fired", "red") if r["fired"] else pill("not fired", "muted")
        why = esc(r["reason"]) if r["fired"] and r.get("reason") else esc(desc)
        rows.append(f'<div class="sx-rule {state}"><div class="id">{badge}</div>'
                    f'<div><div><b>{esc(title)}</b></div><div class="why">{why}</div></div></div>')
    refer = pkg["referral"]["refer"]
    outcome = ('<div class="sx-outcome refer">Recommendation: refer to a dermatologist'
               if refer else '<div class="sx-outcome none">Recommendation: no referral rule fired')
    outcome += ('<small>Rule-based recommendation computed from the model outputs. It supports, and never '
                'replaces, a clinician\'s judgement.</small></div>')
    raw(f'<div class="sx-rules">{"".join(rows)}</div>{outcome}')


def decision_header(pkg: dict, true_label: str | None = None, label_kind: str = "Dataset label") -> None:
    d = pkg["decision"]
    rule = "melanoma threshold" if d["rule"] != "argmax" else "highest probability"
    parts = [pill(f"Prediction: {d['name']}", "teal"), pill(f"confidence {pkg['confidence']:.3f}", "muted"),
             pill(f"rule: {rule}", "muted")]
    if true_label:
        ok = true_label == d["class"]
        parts.append(pill(f"{label_kind}: {CLASS_NAMES.get(true_label, true_label)}", "green" if ok else "amber"))
        parts.append(pill("prediction matches label" if ok else "prediction differs from label",
                          "green" if ok else "amber"))
    raw(f'<div style="margin:4px 0 12px 0">{"".join(parts)}</div>')


def gradcam_summary(g: dict) -> None:
    raw(f"""<div class="sx-grid" style="grid-template-columns: repeat(3, minmax(0,1fr));">
<div class="sx-card"><div class="lbl">Peak region</div><div class="val" style="font-size:1.3rem">{esc(g['peak_region'])}</div>
<div class="note">Cell of a 3 × 3 grid over the image where the map is strongest.</div></div>
<div class="sx-card"><div class="lbl">Top-10% mass</div><div class="val">{g['top10_mass']:.2f}</div>
<div class="note">Share of the map held by its brightest 10% of pixels. Higher means more concentrated.</div></div>
<div class="sx-card"><div class="lbl">Border mass</div><div class="val">{g['border_mass']:.2f}</div>
<div class="note">Share of the map on the image border, often skin or artefacts rather than the lesion.</div></div>
</div>""")
    raw('<div class="sx-note" style="margin-top:8px">Grad-CAM shows where the evidence for the explained class is '
        'concentrated in the image. It does not identify dermoscopic structures and does not prove why the '
        f'model decided. Explained class: <b>{esc(g["explained_class"])}</b>.</div>')


def similar_gallery(pkg: dict, show_images: bool = True) -> None:
    sims = pkg.get("similar_cases") or []
    if not sims:
        st.caption("Similar cases are not available for this image.")
        return
    cols = st.columns(len(sims))
    for col, s in zip(cols, sims):
        path = A.image_path(s["image_id"]) if show_images else None
        with col:
            if path:
                st.image(path, use_container_width=True)
            else:
                raw(f'<div class="sx-card" style="height:120px;display:flex;align-items:center;justify-content:center;'
                    f'color:{MUTED};font-size:.8rem">{esc(s["image_id"])}</div>')
            raw(f'<div class="sx-note">dataset label <b>{esc(s["diagnosis"])}</b> · similarity {s["similarity"]:.3f}</div>')
    raw('<div class="sx-note" style="margin-top:8px">Nearest development images by cosine similarity of model '
        'features, from a lesion-disjoint gallery with no test image. Their labels are context, not proof of '
        'the diagnosis.</div>')


def _cites(claim: dict) -> str:
    fields = claim.get("case_fields") or []
    ev = claim.get("evidence_ids") or []
    if isinstance(fields, str):
        fields = [f for f in fields.split(";") if f]
    if isinstance(ev, str):
        ev = [e for e in ev.split(";") if e]
    items = [f"<code>{esc(f)}</code>" for f in fields] + [f"<code>{esc(e)}</code>" for e in ev]
    return " ".join(items) if items else "no citation"


def claim_card(text: str, claim: dict | None = None, badges: list[str] | None = None,
               state: str = "", number: int | None = None) -> None:
    num = f"<b>{number}.</b> " if number else ""
    kind = pill(claim["kind"], "muted") if claim and claim.get("kind") else ""
    cites = _cites(claim) if claim else ""
    meta = " ".join((badges or [])) + kind + (f" {cites}" if cites else "")
    raw(f'<div class="sx-claim {state}"><div class="tx">{num}{esc(text)}</div><div class="meta">{meta}</div></div>')


def evidence_trace(claims: list[dict], pkg: dict) -> None:
    """For each claim, the exact values of the facts and the evidence text it cites."""
    facts = A.case_facts(pkg)
    ev = A.evidence()
    for i, c in enumerate(claims, 1):
        fields = c.get("case_fields") or []
        ids = c.get("evidence_ids") or []
        if not fields and not ids:
            continue
        lines = [f"**{i}. {c['text']}**"]
        for f in fields:
            lines.append(f"- `{f}` = {facts.get(f, '— not a known fact')}")
        for e in ids:
            s = ev["statements"].get(e)
            if s:
                src = ev["sources"].get(s["source"], {}).get("citation", s["source"])
                lines.append(f"- **{e}**: {s['text']}  \n  <span style='color:{MUTED};font-size:.8rem'>Source: {esc(src)}</span>")
            else:
                lines.append(f"- **{e}**: not in the evidence base")
        st.markdown("\n".join(lines), unsafe_allow_html=True)


def method_legend() -> None:
    raw(f"""<div class="sx-legend" style="grid-template-columns: repeat(3, minmax(0,1fr));">
<div class="sx-card"><div class="t" style="color:{CYAN}">Deterministic checks</div><div class="d">Rule code. Every claim must cite
existing facts or offered evidence; the recommendation must match the referral policy. Checks form, not truth.</div></div>
<div class="sx-card"><div class="t" style="color:{TEAL}">NLI verifier</div><div class="d">Local DeBERTa-v3-large model. Scores
whether the cited sources entail the claim (threshold 0.5). Used inside B4 to repair or remove claims.</div></div>
<div class="sx-card"><div class="t" style="color:#5B4A86">LLM judge</div><div class="d">Claude Opus 5.5, after the run, on a
stratified sample of 150 claims, labelling S / P / U. Used to evaluate the four systems.</div></div>
</div>""")


def section_image(path: str | None, caption: str) -> None:
    if path:
        st.image(path, caption=caption, use_container_width=True)
    else:
        raw(f'<div class="sx-card" style="height:260px;display:flex;align-items:center;justify-content:center;'
            f'color:{MUTED};background:{PANEL};text-align:center">Image not found on this machine.<br>'
            f'Place HAM10000 under data/raw to show it.</div>')
        st.caption(caption)
