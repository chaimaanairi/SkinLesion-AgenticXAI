"""Overview: the first 30 seconds."""

import streamlit as st

from app.ui import artifacts as A
from app.ui import nav
from app.ui.theme import cards, callout, esc, footer, hero, pct, raw, section

hero("",
     "SkinLesion-AgenticXAI",
     "From ensemble prediction to evidence-grounded, auditable explanations. Five deep networks classify a "
     "dermoscopic image, fixed rules decide whether it should be referred, and a language-model agent explains "
     "the result in claims that each cite their source and can be checked.")

c1, c2, _ = st.columns([1, 1, 3])
with c1:
    st.page_link(nav.CASE_EXPLORER, label="Explore a real case", icon=":material/biotech:")
with c2:
    st.page_link(nav.JURY_DEMO, label="Open the presentation", icon=":material/slideshow:")

STAGES = [
    ("01", "Dermoscopic image", "One image of a skin lesion. Only the classifiers ever see it.",
     "The input is a dermoscopic photograph. It goes to the five classifiers and to Grad-CAM. The language model "
     "never receives the image, so it cannot claim to see structures in it."),
    ("02", "Five-model ensemble", "DenseNet201, Swin V2, ViT, ViT-hybrid and Xception vote and average.",
     "Each network outputs a probability for each of the seven HAM10000 classes. The calibrated probabilities "
     "are averaged with equal weights. Melanoma is assigned whenever its probability reaches 0.24, so that "
     "fewer melanomas are missed."),
    ("03", "Referral rules", "Four fixed rules decide whether a clinician should look at the case.",
     "R1 refers malignant predictions, R2 a minority melanoma vote, R3 low confidence and R4 low-confidence "
     "unanimous nevus. The rules and thresholds were fixed on development data before any test image was used. "
     "The language model reports this decision; it cannot change it."),
    ("04", "Visual and similar-case context", "Grad-CAM summary and the five nearest development images.",
     "Grad-CAM is summarised in three numbers (peak region, concentration, border share). Five similar images "
     "come from a lesion-disjoint development gallery. Both are context, not proof."),
    ("05", "LLM explanation", "Claude writes claims; each one cites the facts or evidence it rests on.",
     "The generator receives named case facts, five system facts, the referral policy and statements from a "
     "curated, frozen evidence bank of 40 literature statements. Every claim must cite its sources."),
    ("06", "Verification and repair", "Checks and an NLI model test each claim; failures are repaired or removed.",
     "Deterministic checks test the citations and the recommendation. A local NLI model scores whether the "
     "cited sources entail each claim. In the full agent (B4), rejected claims get one repair round and are "
     "removed if they still fail."),
]

section("How the system works", "Six stages, from pixels to a checked explanation. Select a stage to read more.")
labels = [f"{n} · {t}" for n, t, _, _ in STAGES]
choice = st.radio("Stage", labels, horizontal=True, label_visibility="collapsed", index=0)
active = labels.index(choice)
steps = []
for i, (n, t, d, _) in enumerate(STAGES):
    steps.append(f'<div class="sx-step {"on" if i == active else ""}"><div class="n">{n}</div>'
                 f'<div class="t">{esc(t)}</div><div class="d">{esc(d)}</div></div>')
raw('<div class="sx-journey">' + '<div class="sx-arrow">→</div>'.join(steps) + "</div>")
callout(esc(STAGES[active][3]), "teal")

section("What the experiments show",
        "Measured results, each with its setting. Details, intervals and caveats are on the Research Results page.")
test = A.json_file(str(A.TEST_METRICS))
t7 = A.analysis_table("t7_judge.csv")
t8 = A.analysis_table("t8_judge.csv")
items = []
if test:
    thr = test["mel_threshold_decision"]
    items.append({"label": "Ensemble macro-F1", "value": f"{thr['macro_f1']:.3f}",
                  "note": f"Internal held-out test, {test['n_test_images']} images, lesion-level split, "
                          "melanoma-threshold rule.", "tone": "accent"})
    items.append({"label": "Melanoma recall", "value": pct(thr["melanoma_recall"]),
                  "note": f"Same test set; {pct(test['argmax']['melanoma_recall'])} without the 0.24 threshold.",
                  "tone": "accent"})
if t7 is not None:
    s = t7.set_index("system")
    items.append({"label": "Supported claims, B1 → B4", "value": f"{pct(s.loc['b1','supported_weighted'],0)} → "
                  f"{pct(s.loc['b4','supported_weighted'],0)}",
                  "note": "LLM-judge labels on a 150-claim sample of 200 test cases (weighted). Grounding gives "
                          "the gain; B3→B4 adds no measurable improvement.", "tone": "accent"})
if t8 is not None:
    items.append({"label": "NLI verifier recall", "value": pct(t8.loc[0, "recall_unsupported"]),
                  "note": "Share of not-supported claims (per the judge) that the verifier rejects. A weak "
                          "component, reported openly.", "tone": "warn"})
if items:
    cards(items, columns=len(items))

section("What this system is not")
callout("A research prototype trained on dermoscopic images. It is not a validated medical device and gives no "
        "diagnosis. The explanation is grounded in model outputs and a literature evidence bank, and claim "
        "quality was assessed by an LLM judge.")
footer()
