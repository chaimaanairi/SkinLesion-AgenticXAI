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
    ("Confidence is not correctness", "Probabilities are calibrated on HAM10000 data. A confidence of 0.99 can still "
     "be wrong, as the safety-net case in the Presentation shows."),
    ("Dataset shift", "Trained and tested on dermoscopic images from HAM10000, plus an external ISIC 2018 test. Other "
     "devices, populations and skin types may behave differently; clinical or phone photos are out of scope."),
    ("Similar cases are context", "Neighbours are close in model feature space, not clinically matched. Their labels "
     "do not confirm the diagnosis of the query image."),
    ("Grad-CAM is not a structure detector", "It shows where evidence for a class is concentrated. It does not "
     "identify dermoscopic structures and does not prove why the model decided."),
    ("The LLM never sees the image", "It explains structured model outputs and literature statements. Any claim "
     "about the lesion's appearance has no source and counts as unsupported."),
    ("LLM judge is not ground truth", "Claim labels come from Claude Opus 5.5, of the same model family as the "
     "generator, so the judge may share some of the generator's blind spots."),
    ("Weak verifier", f"Against the judge, the NLI verifier's rejections were right {prec} of the time and it caught "
     f"{rec} of not-supported claims. B4's 100% verifier-supported rate is a property of the mechanism."),
    ("Small explanation sample", "30–40 judged claims per system. Only the gain from grounding (B1 → B2) is clearly "
     "larger than the uncertainty."),
]

section("Limitations")
cols = st.columns(2)
for i, (title, text) in enumerate(ITEMS):
    with cols[i % 2]:
        raw(f'<div class="sx-card" style="margin-bottom:10px"><div style="font-weight:500">{i + 1:02d} · {esc(title)}</div>'
            f'<div class="sx-note" style="margin-top:4px">{esc(text)}</div></div>')

section("What the design does to limit harm")
raw("""<div class="sx-note">
• The referral decision comes from fixed rules, never from the language model, and every explanation must report it.<br>
• Thresholds, prompts, the evidence bank and the verifier were frozen before the test evaluation; a run refuses to start if any of them changes.<br>
• Every claim cites its sources, and the app shows the exact values and statements behind each citation.<br>
• The language model is never given the image or the true diagnosis.<br>
• Negative results (weak verifier, no gain from B3 → B4) are reported, not hidden.
</div>""")
section("Future work")
FUTURE = [
    ("Multimodal data: MILK10k", "An ISIC dataset of 5,240 lesions, each with a paired clinical close-up and "
     "dermoscopic image plus metadata (age, sex, anatomic site, skin tone), most confirmed by histopathology. It "
     "would let the classifier and the agent reason over two image types and patient context."),
    ("Foundation model: PanDerm", "A multimodal dermatology foundation model (Nature Medicine, 2025) pretrained on "
     "over 2 million images from four imaging modalities. It could replace or join the current ensemble members "
     "as a stronger image encoder."),
    ("Mamba-based vision models", "State-space vision backbones as new ensemble members, compared with the current "
     "CNNs and transformers under the same protocol."),
    ("A stronger claim verifier", "An LLM-based or domain-tuned verifier that also catches added interpretations, "
     "the main weakness of the current NLI model."),
    ("Expert-in-the-loop evaluation", "Dermatologist review of the evidence bank and of the explanations, and a "
     "judge from a different model family."),
    ("Fairness and external validation", "Results per skin tone using MILK10k metadata, and further external tests "
     "on ISIC 2019 and 2020."),
]
cols = st.columns(2)
for i, (title, text) in enumerate(FUTURE):
    with cols[i % 2]:
        raw(f'<div class="sx-card accent" style="margin-bottom:10px"><div style="font-weight:500">{esc(title)}</div>'
            f'<div class="sx-note" style="margin-top:4px">{esc(text)}</div></div>')
footer()
