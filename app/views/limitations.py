"""Limitations, responsible AI and future work."""

import streamlit as st

from app.ui import artifacts as A
from app.ui.theme import callout, esc, footer, hero, pct, raw, section

hero("", "Limitations and future work",
     "What this system can and cannot establish, and where the work goes next.")

t8 = A.analysis_table("t8_judge.csv")
rec = pct(t8.iloc[0]["recall_unsupported"]) if t8 is not None else "low"
prec = pct(t8.iloc[0]["precision_rejects"]) if t8 is not None else "low"

ITEMS = [
    ("Research prototype", "Not a validated medical device and not a diagnosis. It supports reasoning about a case; "
     "it does not replace a clinician."),
    ("Dataset scope", "Trained and tested on dermoscopic images from HAM10000, plus an external ISIC 2018 test. Other "
     "devices, populations and skin types may behave differently."),
    ("LLM judge as evaluator", "Claim labels come from Claude Opus 5.5, of the same model family as the generator, "
     "on 30–40 claims per system. Only the gain from grounding (B1 → B2) is clearly larger than the uncertainty."),
    ("Weak verifier", f"Against the judge, the NLI verifier's rejections were right {prec} of the time and it caught "
     f"{rec} of not-supported claims."),
]

section("Limitations")
cols = st.columns(2)
for i, (title, text) in enumerate(ITEMS):
    with cols[i % 2]:
        raw(f'<div class="sx-card" style="margin-bottom:10px"><div style="font-weight:500">{i + 1:02d} · {esc(title)}</div>'
            f'<div class="sx-note" style="margin-top:4px">{esc(text)}</div></div>')

section("Future work")
FUTURE = [
    ("Multimodal data: MILK10k (2025)", "An ISIC dataset (Tschandl et al., 2025) of 5,240 lesions, each with a paired clinical close-up and "
     "dermoscopic image plus metadata (age, sex, anatomic site, skin tone), most confirmed by histopathology. It "
     "would let the classifier and the agent reason over two image types and patient context. Its own "
     "blind test set, the MILK10k Benchmark (479 lesions), would serve as the external test."),
    ("Foundation model: PanDerm", "A multimodal dermatology foundation model (Yan et al., Nature Medicine, 2025) pretrained on "
     "over 2 million images from four imaging modalities. It could replace or join the current ensemble members "
     "as a stronger image encoder."),
    ("Mamba-based vision models", "State-space vision backbones as new ensemble members, compared with the current "
     "CNNs and transformers under the same protocol."),
]
cols = st.columns(3)
for i, (title, text) in enumerate(FUTURE):
    with cols[i]:
        raw(f'<div class="sx-card accent" style="margin-bottom:10px"><div style="font-weight:500">{esc(title)}</div>'
            f'<div class="sx-note" style="margin-top:4px">{esc(text)}</div></div>')
footer()
