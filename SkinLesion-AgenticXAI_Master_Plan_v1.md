# SkinLesion-AgenticXAI — Master's Thesis Master Plan v1.0
**Prepared:** 21 October 2026  
**Status:** Proposed; subject to supervisor approval and feasibility review  
**Proposed title:** An Explainable Agentic AI Framework for Skin Lesion Classification Using CNNs and Vision Transformers

## 1. Purpose and scientific contribution
**Problem:** Skin lesion classifiers may be accurate yet opaque. LLM-generated explanations can make unsupported image-specific clinical claims.  
**Primary question:** Does a bounded agentic workflow with retrieval, verification, and revision reduce unsupported claims compared with conventional single-pass LLM explanations, under comparable model outputs and evidence access?  
**Secondary questions:** How do pretrained Xception and ViT-B/16 compare under lesion-grouped evaluation? How does model agreement relate to uncertainty and explanation behavior?  
**Boundary:** Research decision-support prototype, not a validated diagnosis or clinical triage tool.

## 2. Relationship to previous IEEE publication
The previous paper evaluated five CNN architectures and multiple transformer architectures on HAM10000, with five-fold cross-validation, transfer learning comparisons, and weighted voting. It reported Xception accuracy 0.93, ViT Hybrid accuracy 0.78, CNN ensemble 0.91, and ViT ensemble 0.83. These are **historical reported findings**, not reconstructed or directly comparable test results. The original source code and weights are unavailable. We will **not** recreate all architectures. ViT-B/16 is a new practical choice and is not claimed to be the same ViT Hybrid from the publication. The paper has insufficient implementation detail to reproduce its exact splits, seeds, heads, and ensemble weights. Source: uploaded four-page IEEE paper, Sections III–VI.

## 3. Frozen scope
### Required
1. HAM10000 data audit, correct seven labels (akiec, bcc, bkl, df, mel, nv, vasc), lesion-ID-aware held-out split.
2. ImageNet-pretrained Xception CNN and ViT-B/16 fine-tuning; model-specific preprocessing.
3. 5-fold group-aware cross-validation within the development 80%; final evaluation once on untouched 20% test set. Start with a one-fold smoke test and measure runtime before committing to all 10 fold-runs.
4. Per-class metrics, macro F1, balanced accuracy, confusion matrix, melanoma sensitivity, uncertainty/calibration analysis where feasible.
5. CNN Grad-CAM; compatible ViT attribution (method and limitations documented); qualitative checks and attribution sanity tests.
6. Model agreement (agree/disagree, score differences), without claiming agreement proves correctness.
7. B0 minimal-input LLM, B1 fixed evidence-grounded LLM, Ours bounded tool-using agent with generate → verify → at most one revise cycle.
8. Curated reference retrieval, claim-to-evidence linking, logging of calls and costs.
9. Independent explanation evaluation with a defined rubric, blinded review where possible, and a seeded-claim verification benchmark.
10. Reproducible code, saved configurations and results, thesis writing and figures.
### Conditional / stretch
- Similar-case retrieval (training-only reference index; exclude all images of the same lesion and test-set contamination; assess retrieval quality).
- Two-model probability averaging ensemble (weights/thresholds chosen using validation only).
- Quantitative attribution-in-lesion-mask score, **only if matching segmentation masks are sourced and validated**.
- Streamlit demonstration; optional if time remains.
### Explicitly excluded
- Retraining all ten old models, third classifier, multi-agent swarms, training a large LLM, deployment for clinical use, claims of automated medical diagnosis.

## 4. Data protocol — implement before training
1. Download and record source/version of HAM10000 images and metadata; checksum and image count.
2. Validate label map, `image_id`, `lesion_id`, missing files, duplicates, repeated lesions, class distribution. Never drop distinct images solely because lesion IDs repeat.
3. Fix random seed; reserve approximately 20% of lesions as held-out test, stratifying as feasible while respecting lesion groups; record per-class balance and any rare-class limitations.
4. On the remaining approximately 80%, use 5-fold **stratified group** CV where feasible. Do not leak the held-out test into model selection, threshold setting, retrieval, or prompting.
5. Apply augmentations only to training folds; validation/test are deterministic. Use per-model pretrained transforms (image scaling and channel mean/std); do not assume all models use identical normalization.
6. Compute class weights from each training fold only. Track every split as a CSV manifest and check no lesion-ID intersection.
7. For final fit on the development 80%, use an internal validation subset for early stopping OR preselect training epochs from CV. Never use the test set for early stopping.

## 5. Model experiment protocol
**CNN:** Xception, pretrained ImageNet weights, seven-class classification head, staged head training then partial fine-tuning.  
**Transformer:** ViT-B/16, pretrained ImageNet weights, seven-class head, staged fine-tuning.  
**Training:** PyTorch + timm; AdamW as a starting point, scheduler, weighted loss if justified, early stopping, seeds, checkpoints and logged versions. Batch size and image size must be benchmarked on M5 16GB or Colab; 32 is a target, not a guarantee.  
**Model comparison:** Per-fold macro F1, balanced accuracy, classwise recall/precision, AUROC if appropriate, calibration where feasible; summarize mean ± SD. Report final untouched test results separately. No claim of reproducing IEEE accuracy.  
**Agreement:** Record top-1 agreement and disagreement, margins and calibrated scores if calibration is performed. Agreement is descriptive evidence, not ground truth.

## 6. Explainability protocol
- Xception: Grad-CAM on a documented convolutional layer; save original image, heatmap and overlay.
- ViT: appropriate token attribution or compatible transformer attribution method; document that token attribution is not identical to CNN Grad-CAM.
- Faithfulness checks: occlusion / model randomization on a subset, and attribution stability if feasible.
- Optional segmentation localization: nonnegative attribution mass inside a validated lesion mask divided by total nonnegative attribution mass; compare against mask-area baseline. This does **not** prove morphological findings or clinical correctness.
- Never infer irregular borders, asymmetry or color variegation solely from an attribution heatmap.

## 7. Agentic system (single bounded agent)
**Tool interfaces:** `predict(image)` returns model IDs, class scores and agreement; `get_attribution(image, model)` returns heatmap metadata; `retrieve_references(label)` returns curated passages and source IDs; `retrieve_similar_cases(image)` conditional; `verify_claims(draft, evidence)` returns supported/unsupported/uncertain per claim.  
**Workflow:** inspect prediction → select relevant permitted tools → assemble evidence ledger → draft structured explanation → verify each factual claim → revise once or abstain → final report.  
**Guardrails:** fixed maximum tool calls, deterministic schemas, timeouts, cost cap, no free-form diagnosis, no unsupported per-image morphology, no claims of calibrated clinical risk from raw softmax, no autonomous clinical referral decisions.  
**Report:** predicted class and raw/calibrated score label, model agreement, attribution summary, cited evidence IDs, limitations, status `Consistent` / `Uncertain` / `Review required` as **research flags**, plus a statement that the tool is not a diagnosis.

## 8. Controlled evaluation
- **B0:** single-pass LLM, prediction + attribution summary, minimal evidence.
- **B1:** single-pass LLM, same fixed evidence package available to Ours.
- **Ours:** same base LLM, same permissible evidence corpus and output schema; bounded tool choice, verification and one revision.
- Keep test examples, classifier outputs, prompts/versioned templates, temperatures, model version and evidence pool documented; log tool calls, retrieved evidence, tokens and latency. Because Ours chooses evidence dynamically, distinguish the effect of retrieval from verification with B1 and optional ablations.
- Primary endpoint: **unsupported claim rate** (number unsupported factual claims / all factual claims), assessed against independent evidence and rubric; report confidence intervals where feasible.
- Secondary: citation support precision, seeded-claim detection sensitivity/specificity and AUROC where a scored detector exists, false-positive flag rate, consistency across repeated runs, abstention/review rate, latency, tokens and cost.
- Pilot: 30 cases to test rubric and pipeline. Main target: 50–100 diverse held-out images if independent review capacity permits; preregister sampling and note that references cannot validate lesion-specific visual features. Dermatologist review is preferred but not assumed available.
- **Status thresholds** and any disagreement thresholds are selected on development/validation data, never tuned on the held-out test set. Avoid describing flags as medically validated referral rules.

## 9. Implementation order and acceptance gates
| Gate | Build | Acceptance evidence |
|---|---|---|
| G0 | Mac VS Code, Git, Python environment, private repo, backup | clean clone, dependency lock, MPS detection, README |
| G1 | Dataset manifest + grouped splits | zero lesion-ID leakage, saved counts and class tables |
| G2 | One-fold Xception baseline | checkpoint, test-free validation report, reproducible run |
| G3 | One-fold ViT baseline | checkpoint, validation report, agreement CSV |
| G4 | CV + final training | fold metrics, final untouched test metrics, model cards |
| G5 | XAI outputs | saved overlays, attribution sanity-check report |
| G6 | B0/B1 baselines | structured explanation JSON, evidence logs |
| G7 | Agent + verifier | bounded tool trace, verify/revise tests, abstention behavior |
| G8 | Explanation evaluation | annotated rubric, paired metrics, error analysis |
| G9 | Thesis and release | methods, results, limitations, figures, reproducibility instructions |

## 10. Schedule (21 Oct – late Dec 2026; aggressive)
**Week 1 (Oct 21–27):** G0/G1; thesis outline and 10–15 key papers.  
**Week 2 (Oct 28–Nov 3):** G2; one-fold Xception training, benchmark time and memory.  
**Week 3 (Nov 4–10):** G3; one-fold ViT and agreement; begin G5.  
**Week 4 (Nov 11–17):** G4 full CV if compute permits; otherwise prioritize well-documented hold-out results and agree scope reduction with supervisor.  
**Week 5 (Nov 18–24):** G5 and B0/B1 prototypes; evidence corpus and output schema.  
**Week 6 (Nov 25–Dec 1):** G7 agentic workflow and verification.  
**Week 7 (Dec 2–8):** G8 pilot review and main evaluation.  
**Week 8 (Dec 9–15):** Finish comparisons, robustness and ablations, figures.  
**Weeks 9–10 (Dec 16–31):** Thesis integration, proofreading, supervisor revisions and defense preparation.  
**Every week:** write methodology/results as work is done, commit code, push Git, back up checkpoints and logs. Exact university submission and defense deadlines must be verified with supervisor/institute.

## 11. Tooling and repository structure
**MacBook Pro M5 / 16 GB:** VS Code, Python 3.11/3.12, Git, PyTorch MPS, `timm`, `transformers` as needed, `scikit-learn`, `pandas`, `numpy`, `Pillow`, `opencv-python`, `matplotlib`, `captum`/compatible attribution, `pytest`, `ruff`, Jupyter. Colab for long CV runs. LLM via API with secret key stored only in local `.env`. Zotero for bibliography.  
**Repository:** `SkinLesion-AgenticXAI` (private initially).  
**Suggested directories:** `configs/`, `data/` (ignored raw files), `data/splits/` (safe manifests only), `src/data/`, `src/models/`, `src/xai/`, `src/retrieval/`, `src/agent/`, `src/evaluation/`, `tests/`, `notebooks/`, `docs/`, `reports/`, `outputs/` (ignored), `checkpoints/` (ignored).  
**Backup:** push code daily; store model checkpoints, experiment logs and thesis drafts in cloud plus second independent backup. Never commit patient information, credentials, raw images or model weights.

## 12. Risks and contingency plan
| Risk | Mitigation |
|---|---|
| Training/CV exceeds compute budget | benchmark one fold; run on Colab; freeze architecture; seek supervisor-approved scope reduction rather than silently omit CV |
| No independent clinical annotations | restrict claims to classifier outputs, retrieved reference facts and validated measurements; evaluate evidence support and seeded hallucinations; disclose inability to establish clinical correctness |
| Similar-case retrieval contaminates evaluation | index only development cases; group-filter lesion IDs; evaluate retrieval separately; drop tool if not ready |
| LLM hallucinations persist | verification and abstention; quantify failure, do not promise zero hallucinations |
| No matched lesion masks | qualitative attribution + faithfulness checks; omit quantitative overlap |
| Loss of files | GitHub, Drive, checkpoint copies, locked dependencies, reproducibility logs |
| December deadline | core G0–G3, G5–G8 first; conditional retrieval/ensemble/UI removed; coordinate final scope with supervisor |

## 13. Open decisions to confirm with supervisor
1. Is full 5-fold CV for both models mandatory given the deadline and compute budget?
2. Is the selected ViT-B/16 acceptable instead of the historical ViT Hybrid?
3. Is an independently reviewed 50–100-image explanation evaluation feasible? Is dermatologist feedback accessible?
4. What are the institute's official submission and defense dates?
5. Are externally hosted LLM APIs acceptable under institutional privacy/research policies?

## 14. First concrete session checklist
- [ ] Create/clone private GitHub repo `SkinLesion-AgenticXAI`.
- [ ] Check `python3 --version`, `git --version`, `uname -m` (expect `arm64`).
- [ ] Create `.venv`, install PyTorch, confirm `torch.backends.mps.is_available()`.
- [ ] Add `.gitignore`, README, environment lock and `configs/`.
- [ ] Download HAM10000 from documented source; do not commit images.
- [ ] Generate dataset audit report and lesion-grouped split manifests.
- [ ] Commit and push first reproducible milestone.

---
**Change control:** This document is v1.0. Any additional architecture, new tool, or metric must specify research value, compute/time cost, and whether it displaces an existing deliverable.
