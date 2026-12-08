## D-P2-03: Compute configuration (Phase 2, Task 3)

Hardware: MacBook Pro M5, 16 GB unified memory, Apple MPS, full precision (float32).

| Model | Batch size | Workers | Fine-tuning speed | Time per epoch |
|---|---|---|---|---|
| Xception | 32 | 4 | 23.1 img/s | ~4.6 min |
| ViT-B/16 | 8 | 2–4 | 16.3 img/s | ~6.5 min |

- Xception: batch 32, because BatchNorm needs reasonably large batches (batch 4 was rejected).
- ViT-B/16: batch 8. Batch 16 gave no speed gain on MPS (15.8 img/s), and ViT
  uses LayerNorm, so batch size does not affect normalisation.
- Head-only warm-up epochs are ~4x faster (backbone frozen).
- Estimated 5-fold CV: Xception ~7 h, ViT ~9 h → run overnight locally with
  `caffeinate -i`; no cloud GPU needed.
- Checkpoints store model weights only (no optimizer state): no training is resumed,
  and this cuts the ViT checkpoint from 982 MB to ~330 MB.
- Benchmark runs (limited batches) are kept in experiments/benchmarks/ and are not
  used for performance reporting.

  ## Phase 2 — Final training configuration decision

**Decision:** Use the complete HAM10000 development partition (8,011 images) to train one final Xception model and one final ViT-B/16 model, preserving the held-out test partition (2,004 images) for independent evaluation.

**Evidence:** Five-fold lesion-grouped cross-validation produced mean macro-F1 values of 0.733 ± 0.017 for Xception and 0.747 ± 0.023 for ViT-B/16. The fold-specific best epochs were 6, 14, 16, 8, and 13 for Xception, and 5, 12, 7, 7, and 4 for ViT-B/16.

**Training-duration rule:** Select the median of the five best validation epochs for each architecture. This yields 13 epochs for Xception and 7 epochs for ViT-B/16, including one classifier-only warm-up epoch.

**Fixed settings:** Xception uses batch size 32, four data-loading workers, backbone learning rate 1e-4, and head learning rate 1e-3. ViT-B/16 uses batch size 8, two data-loading workers, backbone learning rate 1e-5, and head learning rate 1e-4. Both use random seed 42, class-weighted cross-entropy, and the same previously established data-augmentation strategy.

**Final training and evaluation:** Initialize both architectures from their original pretrained weights and train on the entire development partition. Do not use early stopping or the held-out test partition for hyperparameter selection. Save the final-epoch model weights, then evaluate each model once on the untouched test partition using accuracy, balanced accuracy, macro-F1, weighted-F1, macro ROC-AUC, melanoma recall, and per-class metrics.

**Limitations:** Training configurations were selected using preliminary pilots and cross-validation rather than an exhaustive hyperparameter search. Median-best-epoch selection is a pragmatic rule and does not guarantee optimal performance on the final development training set.

## D-P2-06: Five additional candidate models (Phase 2b)

Added at the supervisor's request, following the thesis proposal (six candidates:
Xception, InceptionV3, DenseNet201, ViT Hybrid, DINOv2, Swin V2; ViT-B/16 kept).
Fixed before any of them was trained:

| Model | timm weights | Input | Batch | Workers | Benchmark |
|---|---|---|---|---|---|
| InceptionV3 | inception_v3.tv_in1k | 299 | 32 | 4 | 32.1 img/s |
| DenseNet201 | densenet201.tv_in1k | 224 | 32 | 4 | 28.2 img/s |
| ViT Hybrid | vit_base_r50_s16_224.orig_in21k | 224 | 8 | 2 | 11.1 img/s |
| DINOv2-B/14 | vit_base_patch14_dinov2.lvd142m | 224 (native 518) | 8 | 2 | 11.4 img/s |
| Swin V2-T | swinv2_tiny_window8_256.ms_in1k | 256 | 16 | 2 | 22.8 img/s |

- Identical protocol to Xception and ViT-B/16: same lesion-level folds, max 20 epochs,
  1 head-only warm-up epoch, early stopping patience 4 on validation macro-F1, seed 42,
  balanced class weights, AdamW (weight decay 1e-4), dropout 0.3, gradient clipping 1.0.
- Learning rates by family: CNN 1e-4 / 1e-3; transformer 1e-5 / 1e-4.
- CNNs use batch 32 for stable BatchNorm statistics; transformer batch sizes were chosen
  for speed and memory (all fit in 16 GB without memory errors).
- DINOv2 runs at 224 x 224; timm interpolates its pretrained position embeddings to a
  16 x 16 patch grid (verified: pretrained features differ from random initialisation).
- These models were added after the Xception and ViT-B/16 test results were seen. No
  setting was tuned for them; each will be evaluated once on the test set, under the
  same frozen rules.
## D-P2-07: Final ensemble frozen before test evaluation

**Decision.** The Stage 3 ensemble is the equal-weight mean of five temperature-calibrated
models (DenseNet201, Xception, Swin V2, ViT Hybrid, ViT-B/16), followed by one ensemble
temperature (T_ens = 0.675) and a melanoma threshold of 0.24. Frozen in
`configs/frozen_ensemble.json`.

**How it was chosen.** `fusion_study.py` compared single models, CNN-only, transformer-only and
cross-family ensembles (equal vs NLL-optimised weights, with vs without calibration) on
cross-fitted OOF predictions. The rule was fixed before the run: highest OOF macro-F1 among
calibrated configurations; within 0.005 of the best, fewer models, then equal weights.
Result: OOF macro-F1 0.813, +0.031 [+0.017, +0.045] over Swin V2 alone (image-level bootstrap).

**Ensemble temperature (added after the fusion run).** Averaging calibrated members made the
ensemble under-confident (OOF ECE 0.089). One temperature on the averaged probabilities,
cross-fitted, reduced ECE to 0.010 without changing any predicted class, so the selection is
unaffected. Reported as a post-selection calibration step.

**Status.** OOF numbers are development / model-selection results. The held-out test set is
used once for this ensemble; Xception and ViT test results were seen earlier in Phase 2.

## D-P2-08: ISIC 2018 Task 3 cross-benchmark evaluation

**Decision.** The seven final models and the frozen ensemble (D-P2-07) are evaluated once, unchanged,
on the 1,512 official ISIC 2018 Task 3 test images. No parameter is fitted on these images.

**Overlap audit (before any model saw the images).** No shared image IDs, no exact duplicates
(SHA-256), no near-identical images (256-bit dHash, thumbnail correlation < 0.99). ISIC Archive
lesion IDs (validated one-to-one against the 7,470 HAM10000 lesions) show that none of the 1,223
ISIC 2018 test lesions occurs in HAM10000. The benchmark is therefore lesion-disjoint from all
training and HAM10000 test data; no images are excluded.

**Reporting.** Balanced accuracy (the challenge's ranking metric), macro-F1, melanoma recall and
calibration, with lesion-cluster bootstrap CIs. Called a cross-benchmark evaluation: the images
partly share institutional sources with HAM10000, so it is not independent clinical validation.

## D-P4-01: Grad-CAM for the frozen ensemble (visual attribution)

**Decision.** Each of the five frozen ensemble members (D-P2-07) produces a Grad-CAM map for the
class the ensemble predicts, at its last feature layer (DenseNet201 `features`, Xception `act4`,
ViT-B/16 and ViT Hybrid `blocks[-1].norm1` with patch tokens reshaped to 14 x 14, Swin V2
`layers[-1]`). Every map is mapped back to the original image through the member's own resize
and centre crop; the ensemble map is the equal-weight mean on the region all members see.

**Out-of-fold analysis (no test image used).** Each development image is explained by the
cross-validation models that never saw it, with cross-fitted member and ensemble temperatures.
On all analysed images the fold models reproduced the stored out-of-fold predictions within
numerical tolerance (largest difference 4e-5).

**Results.**
- Error detection (1,500 images, 300 per fold): low map agreement does not mark errors (AUROC
  0.44, against 0.88 for low confidence and 0.82 for vote disagreement) and adds nothing to
  them (cross-validated AUROC 0.872 without, 0.871 with). Unanimous errors show higher map
  agreement than unanimous correct predictions (0.34 vs 0.24).
- Localisation (same 1,500 images, HAM10000 lesion masks, doi:10.7910/DVN/DBW86T): 61% of the
  ensemble map lies on the lesion against 47% for a uniform map; the map's maximum is on the
  lesion in 93% of images. Localisation is unrelated to errors (AUROC 0.48). Xception is the
  most lesion-focused member; the ViT Hybrid and Swin V2 maps are close to uniform, possibly
  because of the target layer, so they are not interpreted individually.
- Faithfulness (200 images, 40 per fold; 16-pixel blocks replaced by a Gaussian blur, radius
  10): Grad-CAM order beats the reverse order on deletion (AUC 0.71 vs 0.82, better on 82% of
  images) and insertion (0.82 vs 0.72, 81%), both p < 1e-16 (Wilcoxon). Against a random order,
  insertion is better (90% of images) and deletion shows no overall difference, because many
  scattered blurred blocks create artefacts of their own.

**Design change after the 2-image check.** The faithfulness test was first planned with a random
control only. The check showed that scattered random blocks lower the prediction through
artefacts, so the reverse (least important first) order was added as the main control before
the full run. No result of the full run was seen before this change.

**Consequence for the agent.** Uncertainty is signalled by ensemble confidence and vote
disagreement, not by map agreement. Grad-CAM maps are used to explain where the visual evidence
lies, including for wrong predictions, where the maps remain faithful.

**Limitation.** The blur baseline keeps colour and overall shape: blurring the whole analysed
region lowers the predicted-class probability only from 0.88 to 0.67 on average.

## D-P4-02: Similar-case retrieval and patient metadata as evidence

**Question.** Can evidence beyond the ensemble's own outputs catch what the ensemble gets wrong,
in particular the shared errors (all five members wrong, mostly melanoma and benign keratosis)?
Both studies use out-of-fold data only; no test image is used.

**Retrieval (1,500 development images, 300 per fold).** Embeddings: the frozen members' pre-logit
features from the fold models that never saw the query, L2-normalised; similarity = mean cosine
over the five members. Gallery: the other four folds (lesion-disjoint). The fold models reproduced
the stored out-of-fold predictions (largest difference 1.9e-7).
- As a search, retrieval works: the nearest case has the true diagnosis for 87% of queries (78%
  averaged over classes); melanoma 59% against a prevalence of 11%.
- As independent evidence, it adds nothing: a 10-neighbour vote matches the ensemble (balanced
  accuracy 0.802 vs 0.805), is right on 21 of the ensemble's 174 errors but wrong on 28 images
  the ensemble gets right, and is right on none of the 33 shared errors (neighbour support for the
  wrong prediction 0.99). Error detection is unchanged (AUROC 0.872 with and without neighbour
  support). Only 12 of 61 missed melanomas have 3 or more melanoma neighbours, against 65 of
  1,340 non-melanomas.
- Interpretation: the similarity comes from the same models, so retrieval inherits their blind
  spots.

**Metadata (all 8,011 development images).** Multinomial logistic regression on age, sex and body
site, trained on the other folds; dx_type excluded because it reveals the label.
- Alone: balanced accuracy 0.196, melanoma AUROC 0.72.
- With the ensemble: stacking lowers balanced accuracy (0.813 to 0.795); finding melanomas among
  images not called melanoma 0.903 to 0.909; error detection 0.874 to 0.876; 4 of 291 shared
  errors corrected.

**Exploratory follow-up (not pre-specified).** On the 5,593 unanimous predictions (153 wrong),
confidence still separates errors (AUROC 0.844). The metadata signal (0.711) disappears within
predicted classes (0.42 to 0.56), except for nevus predictions (0.68). Within unanimous nevus
predictions (4,368; 78 wrong, of which 58 melanoma and 18 benign keratosis), raw confidence gives
AUROC 0.875; referring the 10% least confident catches 43 of 78 errors and 33 of 58 missed
melanomas. Adding metadata does not improve this (cross-validated AUROC 0.866; 28 of 58 missed
melanomas). A first version of this check used an unscaled, regularised logistic model, which
understated confidence (0.776); the corrected version is reported.

**Decision.**
- Retrieval is kept in the agent as a case-based explanation (similar confirmed cases), not as an
  uncertainty or correction signal.
- Metadata is not used as evidence for the diagnosis or for error detection.
- Shared errors cannot be detected by vote disagreement, but confidence partly detects them.
  Candidate agent rule: refer unanimous nevus predictions below a confidence threshold. The
  threshold is fixed on development data when the agent configuration is frozen, and the rule is
  evaluated once on the HAM10000 test set in Stage 5.

## D-P4-03: Agent referral rules (frozen on development data)

**Decision.** Recommendations follow four rules applied to the frozen ensemble (D-P2-07); a case is
referred if any fires. R1: the decision (argmax, melanoma if p(mel) >= 0.24) is melanoma, basal
cell carcinoma or actinic keratosis/intraepithelial carcinoma. R2: at least one member votes
melanoma but the decision is not melanoma. R3: ensemble confidence below the 20th percentile of
development confidence (T_CONF = 0.7514). R4: all five members vote nevus, the decision is nevus,
and confidence is below the 10th percentile of such cases (T_NV = 0.9182; D-P4-02). Thresholds
are in configs/frozen_agent.json.

**Data.** Cross-fitted out-of-fold predictions of all 8,011 development images; no test image.

**Choice of R3 level.** Levels of 5-25% were compared before freezing. Without R3, 37.3% of
images are referred and 50 of 891 melanomas are not. R3 at 20% raises referral to 41.6% (28.1%
of benign lesions) and leaves 33 of 891 melanomas and 45 of 1,563 malignant lesions unreferred;
accuracy on retained cases is 0.982. Going to 25% adds 1.1% referrals for one more melanoma, so
20% was chosen as the point of diminishing returns.

**Evaluation.** The frozen rules are evaluated once on the HAM10000 test set in Stage 5.
Referral rates reflect HAM10000's high share of malignant lesions and are not clinic estimates.

## D-P4-04 Explanation generator and claim verifier

**Decision.** The explanation is generated by a pinned LLM (gemini-3.6-flash,
provider-default temperature, seed 0) from the case package only. The image and
the true diagnosis are never sent. The package is flattened into fixed keys
(case facts), completed by five fixed system facts (`system.*`), the evidence
statements selected for the case (decision, most likely alternative, general),
and the referral policy. The output is structured: a summary, 4 to 8 claims,
an uncertainty statement and a recommendation. Every claim cites case-fact keys
or evidence IDs.

Verification has two layers.
1. Deterministic checks (`src/agent/checks.py`). Errors: a claim without
   citation, an unknown case-fact key or evidence ID, evidence not offered for
   the case, a recommendation that contradicts `referral.refer`. Warnings: a
   number not found in the cited facts or evidence, and a dermoscopic structure
   named in a claim about the case.
2. Support (`src/agent/verifier.py`). A local NLI model
   (DeBERTa-v3-large, MNLI/FEVER/ANLI/LING/WANLI), independent of the
   generator, scores whether the cited support alone entails the claim. Cited
   facts are rendered as plain sentences with their exact values; leading
   attribution phrases ("in general literature") are removed before scoring.
   A claim is supported if the entailment probability is at least 0.5.
   Version nli_v2 also states full counts as "all N (N of N)", adds a range
   sentence when several similarities are cited, and splits a compound claim
   that fails as a whole into clauses, accepting it only if every clause is
   entailed.

**Rationale.**
- No image to the LLM: the generator cannot then claim to see dermoscopic
  structures, and every statement about the case is traceable to a model
  output.
- Citations at claim level make each claim testable; a true claim with the
  wrong citation counts as unsupported.
- An NLI verifier from another model family avoids the generator judging
  itself, runs locally at no cost and gives a reproducible score.
- System facts give a citable source to statements about how the system works
  (similar cases are context, Grad-CAM is not a feature detector), which are
  otherwise uncheckable.

**Pilot (development data, 20 cases, 5 strata of 4).** Not an evaluation; used
only to develop the prompt and the checks.
- generator_v1: 20/20 valid outputs, 20/20 passed the deterministic checks;
  no dermoscopic-structure warning; 42 number warnings, mostly checker false
  alarms ("top 10%", vote counts for non-decision classes, thresholds inside
  cited rule reasons). One real error: when the melanoma threshold assigned
  the decision, claims attributed the top-class confidence to melanoma.
  Mean tokens in/out/thinking 2,794 / 740 / 2,104.
- generator_v2: adds `decision.probability` and per-class vote counts; states
  how to report a threshold-assigned melanoma; Grad-CAM peak is an image
  region, not "on the lesion". Its run stopped after 2 cases at the free-tier
  daily limit and was superseded by v3.
- generator_v3: system facts; no attribution framing or widening of
  literature statements; every number must appear in the cited facts.
  19 of 20 cases (one lost to the daily limit): 18/18 valid outputs passed the
  deterministic checks with no warnings. The threshold-assigned melanoma cases
  are now reported correctly. Mean tokens in/out/thinking 3,260 / 615 / 2,097;
  mean latency 24 s.
- Verifier development. On v1 claims, the first version accepted 51.9%: facts
  were rendered with two decimals and claims carried framing ("in general
  literature"). Exact values and framing removal (nli_v1) gave 78.2%. On v3
  claims nli_v1 accepted 85.6%; most rejections were correct claims ("all 5"
  against "5 of the 5", similarity ranges, compound sentences), fixed in
  nli_v2.
- Final pilot comparison with nli_v2: v1 81.2% supported, v3 94.7% (case 0.89
  vs 0.96, evidence 0.81 vs 1.00, limitation 0.47 vs 0.96, policy 0.85 vs
  0.84). nli_v2 still rejects the real v1 errors (a reason stated without its
  source, advice not in the evidence, widened literature statements). Of the
  7 v3 rejections, 3 are under-cited policy claims and 4 are false alarms.
  Verifier tuning stops here: nli_v2 is frozen, and its precision and recall
  are measured on the Stage 5 human labels.
- Model identity. Every request for gemini-3.5-flash was served by
  gemini-3.6-flash, detected through the returned model ID in the log. The
  generator now requests gemini-3.6-flash by name and flags any mismatch.

**Consequences.**
- Prompt versions are files (`src/agent/prompts/generator_vN.md`); a change is
  a new file, never an edit. Every call is logged with model requested and
  returned, prompt hash, evidence version, package hash, tokens and latency.
- The NLI threshold (0.5) is provisional. It may be adjusted once, on human
  labels of the pilot claims (development data, Pass B of the annotation
  guidelines), and is then frozen. It is never tuned on Stage 5 cases; there,
  verifier precision, recall and F1 are reported against the human labels.
- The free tier (20 requests per day per model) is enough for debugging only;
  Stage 5 uses the paid tier of the same pinned model with a spending cap.
- Frozen for Stage 5, once the evidence base is frozen: gemini-3.6-flash,
  prompt generator_v3 (repair_v1 for the full agent), verifier nli_v2 with
  the threshold fixed on the pilot labels, and the evidence base version then
  in force.

## D-P4-05 Stage 5 generator, evidence freeze and run configuration

**Decision.** Stage 5 uses one LLM, Claude Sonnet 5.5 (`claude-sonnet-5-5`,
effort medium; the model accepts no temperature setting), for all four systems B1–B4. The research question compares
explanation methods with the same model, not LLM providers. Structured output
is obtained through one forced tool call whose input schema is the explanation
schema. The Gemini adapter remains in the code; the prompt and verifier were
developed with gemini-3.6-flash (D-P4-04).

**Rationale.**
- One model isolates the effect of evidence, evidence selection and
  verification (B1→B2→B3→B4).
- The free Gemini tier (20 requests per day) cannot support Stage 5; with a
  paid tier required either way, the author chose Claude. Estimated Stage 5
  cost at listed prices ($2 / $10 per million input / output tokens): about
  $10–15.
- The verifier (DeBERTa NLI, nli_v2, threshold 0.5) is independent of the
  generator and unchanged.

**Evidence base.** Version 1.0 is frozen after a statement-by-statement check
against the cited sources by the author (evidence/evidence_review.csv,
evidence/evidence_freeze.json with the SHA-256). No clinical expert review is
claimed.

**Run configuration.** Each comparison run writes run_config.json (provider,
model, temperature, prompt names and hashes, repair prompt hash, evidence
version and hash, verifier model, version and threshold, case-list hash) and
refuses to continue if any of these changes. Stage 5 runs refuse an unfrozen
evidence base.

**Order.** A short development trial with Claude on pilot cases (debugging
only), then the 200 test packages (final models, development-only gallery,
leakage audit passed), then the B1–B4 run. Nothing is changed after test
outputs are seen. The 0.5 verifier threshold is a prespecified value retained
after development, not an optimised one.

## D-P4-05 Stage 5 generator, evidence freeze and run configuration

**Decision.** Stage 5 uses one LLM, Claude Sonnet 5.5 (`claude-sonnet-5-5`,
effort medium; the model accepts no temperature setting), for all four systems B1–B4. The research question compares
explanation methods with the same model, not LLM providers. Structured output
is obtained through one forced tool call whose input schema is the explanation
schema. The Gemini adapter remains in the code; the prompt and verifier were
developed with gemini-3.6-flash (D-P4-04).

**Rationale.**
- One model isolates the effect of evidence, evidence selection and
  verification (B1→B2→B3→B4).
- The free Gemini tier (20 requests per day) cannot support Stage 5; with a
  paid tier required either way, the author chose Claude. Estimated Stage 5
  cost at listed prices ($2 / $10 per million input / output tokens): about
  $10–15.
- The verifier (DeBERTa NLI, nli_v2, threshold 0.5) is independent of the
  generator and unchanged.

**Evidence base.** Version 1.0 is frozen after a statement-by-statement check
against the cited sources by the author (evidence/evidence_review.csv,
evidence/evidence_freeze.json with the SHA-256). No clinical expert review is
claimed.

**Run configuration.** Each comparison run writes run_config.json (provider,
model, temperature, prompt names and hashes, repair prompt hash, evidence
version and hash, verifier model, version and threshold, case-list hash) and
refuses to continue if any of these changes. Stage 5 runs refuse an unfrozen
evidence base.

**Order.** A short development trial with Claude on pilot cases (debugging
only), then the 200 test packages (final models, development-only gallery,
leakage audit passed), then the B1–B4 run. Nothing is changed after test
outputs are seen. The 0.5 verifier threshold is a prespecified value retained
after development, not an optimised one.

## D-P5-01 Stage 5 claim evaluation: LLM judge instead of human annotation (2026-12-08)

Decision: the 150-claim Stage 5 sample (seed 2027, strata system x verifier outcome)
is labelled S/P/U by an LLM judge (claude-opus-5-5, a different model from the
generator claude-sonnet-5-5), using the annotation guidelines and exactly the sources
shown to a human annotator (scripts/llm_judge.py, judge.csv). Results are weighted to
all claims by stratum (T7) with 95% bootstrap CIs within strata (T7, T10).

Why: manual annotation was started (40 claims) but could not be completed reliably;
the author discarded all manual labels. Six exact-copy claims were pre-labelled S by
text match (scripts/prefill_exact.py); the judge labelled all 150 independently and
called all six S.

Results (judge-supported rate, weighted): B1 0.300 [0.133, 0.467]; B2 0.879
[0.735, 0.991]; B3 0.948 [0.860, 0.995]; B4 0.950 [0.875, 1.000]. Unsupported (U):
B1 0.367, B2-B4 0.000. Differences: B2-B1 +0.579 [0.343, 0.782]; B3-B2 +0.069
[-0.066, 0.223]; B4-B3 +0.002 [-0.090, 0.108]. Verifier vs judge (T8): precision of
rejections 0.168, recall of not-supported claims 0.106.

Interpretation: grounding with structured case data, evidence and claim-level
citations is the effective component. Evidence selection and verify-and-repair show
no measurable gain at this sample size; the B4 100% verifier-supported rate is by
construction. The NLI verifier misses added interpretations (P) and rejects many
supported sentences.

Limitations: the judge is not validated against human labels; judge and generator
are from the same model family; 30-40 claims per system; no expert review of the
evidence base.
