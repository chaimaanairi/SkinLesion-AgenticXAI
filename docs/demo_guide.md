# Jury demonstration guide

A 10–12 minute walkthrough for the thesis defence, using the **Jury Demo** page
of the showcase app. The demo uses only saved research artifacts: it loads no
model and makes no API call, so it works offline.

## Before the defence (once)

1. Make sure HAM10000 images are under `data/raw/` (the demo shows them).
2. Export the Grad-CAM pictures of the demo cases (needs the models, about a minute):
   ```bash
   python -m scripts.export_demo_assets
   ```
   Each line should say `matches saved package`.
3. Start the app and click through all ten slides once:
   ```bash
   streamlit run app/showcase.py
   ```
4. Put the browser in full screen (Ctrl + Cmd + F on Mac) and zoom so a slide fits without scrolling.

## The curated cases

Listed in `app/demo_cases.json`, all from the Stage 5 test set:

| Case | Role | What it shows |
| --- | --- | --- |
| ISIC_0031972 | Melanoma, referred | 4 of 5 vote melanoma, confidence 0.70; R1 and R3 fire |
| ISIC_0027637 | Straightforward | Unanimous nevus, confidence above 0.999, no referral, no repair needed |
| ISIC_0028085 | Ensemble disagreement | 3 vote nevus, 2 vote BCC, but averaged probability favours BCC (0.59) |
| ISIC_0026296 | Safety net (R4) | Labelled melanoma, all five vote nevus; confidence 0.91 < 0.92, so R4 refers it |
| ISIC_0031439 | Verification and repair | Two draft claims rejected, one removed after repair |

Default for slides 2–7: **ISIC_0031972**. Switch to **ISIC_0026296** if the jury asks
"what happens when the models are confidently wrong?".

## Script (about one minute per slide)

1. **The problem.** Seven look-alike classes, strong imbalance, the dangerous ones are rare. A label and a number are not enough. State the research question.
2. **A real image.** A test image never used for development. The language model will never see it.
3. **The ensemble decides.** Five networks, calibrated probabilities, the melanoma threshold (amber tick). Agreement and disagreement.
4. **Where the models focus.** Grad-CAM per member and for the ensemble, summarised in three numbers. Stress: location, not structures.
5. **Similar cases.** Five nearest development images. Context, not proof.
6. **Referral.** Prediction and referral are different. Four fixed rules, frozen before testing. The LLM must report this decision and cannot change it.
7. **The agent explains.** Each claim cites the facts or evidence it rests on; open the evidence trace for one claim.
8. **B1 to B4.** Free text without citations versus the full agent; then the repair example with a rejected and a removed claim.
9. **What we measured.** Grounding raises judge-supported claims (B1 → B2, the only interval that excludes zero). Selection and verify-and-repair add no measurable gain. The verifier catches about one in ten not-supported claims: an honest negative result.
10. **Limits and contribution.** Read the limits aloud; end on the next steps.

## Likely questions and where to answer them

| Question | Where |
| --- | --- |
| How good is the classifier? | Research Results, sections 1–2 (internal and ISIC 2018 test) |
| Why is B4 at 100%? | Agentic AI Lab callout; Research Results section 3 |
| Who labelled the claims? | Agentic AI Lab, "Who judges what"; Limitations 08 |
| Can I see it run live? | Case Explorer: development image, then Generate explanation, then Verify and repair (needs internet and the API key) |
| Where is this in the code? | Architecture, "Inspect a component" |

## If something fails

- **Live part fails** (no internet, API error, models slow): stay in the Jury Demo; it does not depend on them.
- **Grad-CAM slide shows an info box**: the export step was not run; describe the metrics shown instead.
- **App will not start**: the old inspector still works with `streamlit run app/streamlit_app.py`.
