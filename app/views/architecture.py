"""Architecture: components, data flow and where each one lives in the code."""

import streamlit as st

from app.ui.theme import callout, esc, footer, hero, raw, section

hero("System architecture", "How the parts <span>fit together</span>",
     "Components, the data that moves between them, and the file that implements each one. Solid boxes run live "
     "in the Case Explorer; dashed boxes are research components shown here from saved experiments.")

# (id, label, x, y, live)
NODES = [
    ("img", "Dermoscopic image", 20, 150, True),
    ("pre", "Preprocessing", 190, 150, True),
    ("cls", "Five classifiers", 360, 150, True),
    ("ens", "Ensemble + calibration", 530, 150, True),
    ("thr", "Melanoma threshold", 700, 90, True),
    ("ref", "Referral rules R1–R4", 870, 90, True),
    ("cam", "Grad-CAM", 530, 260, True),
    ("knn", "Nearest neighbours", 530, 40, True),
    ("pkg", "Case package", 870, 220, True),
    ("evb", "Evidence bank (40)", 700, 340, True),
    ("sel", "Evidence selection", 870, 340, True),
    ("gen", "Explanation generator", 1040, 280, True),
    ("chk", "Deterministic checks", 1040, 400, True),
    ("nli", "NLI verifier", 870, 460, True),
    ("rep", "Repair & removal (B4)", 1040, 520, True),
    ("evl", "Evaluation artifacts", 700, 520, False),
]
EDGES = [("img", "pre"), ("pre", "cls"), ("cls", "ens"), ("ens", "thr"), ("thr", "ref"), ("cls", "cam"),
         ("cls", "knn"), ("ref", "pkg"), ("cam", "pkg"), ("knn", "pkg"), ("ens", "pkg"), ("evb", "sel"),
         ("pkg", "gen"), ("sel", "gen"), ("gen", "chk"), ("chk", "nli"), ("nli", "rep"), ("rep", "gen"),
         ("rep", "evl"), ("nli", "evl")]
W, H = 150, 46

INFO = {
    "img": ("A dermoscopic image of one lesion. Only the classifiers and Grad-CAM see it; the language model never does.", "app/views/case_explorer.py, data/raw"),
    "pre": ("Resizing and normalisation for each network, as in training.", "src/data/transforms.py"),
    "cls": ("DenseNet201, Swin V2, ViT, ViT-hybrid and Xception, each giving seven class probabilities.", "src/models/factory.py, configs/frozen_phase2b.json"),
    "ens": ("Member temperature scaling, equal-weight average, ensemble temperature. Frozen before any ensemble test evaluation.", "configs/frozen_ensemble.json, src/evaluation/ensemble_calibration.py"),
    "thr": ("Melanoma is assigned when its probability reaches 0.24; otherwise the top class wins.", "configs/frozen_ensemble.json, configs/frozen_agent.json"),
    "ref": ("R1 malignant class, R2 minority melanoma vote, R3 confidence below 0.75, R4 unanimous nevus below 0.92. Fixed on development data.", "configs/frozen_agent.json, src/agent/case_package.py"),
    "cam": ("Grad-CAM for the explained class, per member and for the ensemble, summarised as peak region, top-10% mass and border mass.", "src/explainability/gradcam.py"),
    "knn": ("Five nearest development images by cosine similarity of model features; the gallery holds no test image or test lesion.", "src/agent/case_package.py, scripts/build_final_gallery.py, scripts/audit_gallery_leakage.py"),
    "pkg": ("All model outputs as named facts (decision.*, votes.*, referral.*, gradcam.*, similar.*) plus five system facts.", "src/agent/case_package.py, src/agent/explainer.py (case_facts)"),
    "evb": ("40 short literature statements on the seven diagnoses and HAM10000, each with its source. Frozen as version 1.0 with a SHA-256 hash.", "evidence/evidence_base.yaml, evidence/evidence_freeze.json"),
    "sel": ("Offers general statements plus those for the decided class and the alternative (B3, B4); B2 offers all 40.", "src/agent/explainer.py, src/agent/variants.py"),
    "gen": ("Claude Sonnet 5.5 writes a summary, cited claims, uncertainty and a recommendation under a JSON schema.", "src/agent/explainer.py, src/agent/prompts/generator_v4.md"),
    "chk": ("Citation present and valid, evidence offered, recommendation matches the policy; warnings for unsourced numbers and named structures.", "src/agent/checks.py"),
    "nli": ("DeBERTa-v3-large NLI scores whether the cited sources entail each claim (nli_v3, threshold 0.5).", "src/agent/verifier.py"),
    "rep": ("Rejected claims go back once with their reasons; claims still rejected are removed and the recommendation is set by policy.", "src/agent/agent.py, src/agent/prompts/repair_v1.md"),
    "evl": ("Stage 5: 200 cases × 4 systems, automatic measures, 150-claim LLM-judge sample, bootstrap intervals.", "scripts/run_comparison.py, scripts/analyse_stage5.py, scripts/llm_judge.py, experiments/agent/stage5/"),
}

pos = {n: (x, y) for n, _, x, y, _ in NODES}
lines = []
for a, b in EDGES:
    (x1, y1), (x2, y2) = pos[a], pos[b]
    sx, sy = x1 + W, y1 + H / 2
    tx, ty = x2, y2 + H / 2
    if x2 <= x1:  # backward or same column: route from bottom/top
        sx, sy, tx, ty = x1 + W / 2, y1 + (0 if y2 < y1 else H), x2 + W / 2, y2 + (H if y2 < y1 else 0)
    lines.append(f'<path d="M{sx},{sy} C{(sx + tx) / 2},{sy} {(sx + tx) / 2},{ty} {tx},{ty}" '
                 f'stroke="#B9AE99" stroke-width="1.6" fill="none" marker-end="url(#arr)"/>')
boxes = []
for n, label, x, y, live in NODES:
    dash = "" if live else 'stroke-dasharray="5 4"'
    stroke = "#2F5A3E" if n in ("gen", "chk", "nli", "rep") else ("#D9D0BE" if live else "#8A6420")
    boxes.append(f'<rect x="{x}" y="{y}" width="{W}" height="{H}" rx="9" fill="#FFFDF8" stroke="{stroke}" '
                 f'stroke-width="1.4" {dash}/><text x="{x + W / 2}" y="{y + H / 2 + 4}" text-anchor="middle" '
                 f'fill="#1F2430" font-size="12.5" font-family="Inter, -apple-system, sans-serif">{esc(label)}</text>')
svg = (f'<svg viewBox="0 0 1210 590" width="100%" style="max-width:1210px" xmlns="http://www.w3.org/2000/svg">'
       '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
       '<path d="M0,0 L10,5 L0,10 z" fill="#B9AE99"/></marker></defs>'
       + "".join(lines) + "".join(boxes)
       + '<text x="20" y="580" fill="#6B6558" font-size="12" font-family="Inter, sans-serif">Green outline: agent '
         'components · dashed amber: saved research experiments · arrows: data flow</text></svg>')
section("Data flow")
raw(f'<div class="sx-card" style="padding:18px;overflow-x:auto">{svg}</div>')

section("Inspect a component", "Choose a component to see what it does and where it is implemented.")
labels = {n: label for n, label, *_ in NODES}
choice = st.selectbox("Component", list(labels), format_func=lambda n: labels[n])
what, where = INFO[choice]
callout(f"<b>{esc(labels[choice])}</b><br>{esc(what)}<br><span style='color:#6B6558'>Code: {esc(where)}</span>", "teal")

section("Live in this app versus shown from saved experiments")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Live (Case Explorer)**\n\n- Five classifiers, ensemble, threshold, referral rules\n- Grad-CAM maps "
                "and summary\n- Nearest development images (development mode)\n- Explanation generation (API call, on "
                "request)\n- Deterministic checks, NLI verifier, one repair round (on request)")
with c2:
    st.markdown("**From saved experiments**\n\n- B1–B4 outputs of the Stage 5 run (Agentic AI Lab)\n- LLM-judge "
                "labels of the 150-claim sample\n- Classification metrics on the internal and ISIC 2018 test sets\n"
                "- Bootstrap intervals and cost of the run\n- Everything in the Presentation")
footer()
