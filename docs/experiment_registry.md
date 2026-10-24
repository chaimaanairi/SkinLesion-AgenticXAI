
# SkinLesion-AgenticXAI — Experiment Registry

This document tracks all planned and completed research
experiments.

Only record experimental results obtained from actual runs.

## Experiment Status

- Planned: Not started
- Running: Execution in progress
- Completed: Outputs verified and saved
- Failed: Execution failed; investigate
- Skipped: Removed from the experimental scope

## Dataset Preparation

| ID | Experiment | Status |
|---|---|---|
| D1 | HAM10000 download verification | Completed |
| D2 | Metadata inspection | Completed |
| D3 | Image integrity and duplicate analysis | Planned |
| D4 | Lesion-level 80/20 split | Planned |
| D5 | Five group-aware CV folds | Planned |
| D6 | Model-specific preprocessing | Planned |
| D7 | Training augmentation and class weights | Planned |

## Classification Experiments

| ID | Experiment | Status |
|---|---|---|
| M1 | Xception transfer-learning pilot | Planned |
| M2 | ViT-B/16 transfer-learning pilot | Planned |
| M3 | Xception 5-fold CV | Planned |
| M4 | ViT-B/16 5-fold CV | Planned |
| M5 | Final model training | Planned |
| M6 | Held-out test evaluation | Planned |
| M7 | CNN–ViT agreement analysis | Planned |
| M8 | Probability-averaging ensemble (optional) | Planned |

## Explainability Experiments

| ID | Experiment | Status |
|---|---|---|
| X1 | Xception Grad-CAM | Planned |
| X2 | ViT attribution | Planned |
| X3 | Attribution sanity checks | Planned |

## Agentic AI Experiments

| ID | Experiment | Status |
|---|---|---|
| A1 | B0 minimal LLM baseline | Planned |
| A2 | B1 evidence-grounded LLM | Planned |
| A3 | Agentic tool-calling workflow | Planned |
| A4 | Claim verification and revision | Planned |

## Evaluation Experiments

| ID | Experiment | Status |
|---|---|---|
| E1 | Independent explanation-evaluation set | Planned |
| E2 | B0 vs B1 vs Ours | Planned |
| E3 | Unsupported claim analysis | Planned |
| E4 | Evidence attribution evaluation | Planned |
| E5 | Verification error analysis | Planned |
| E6 | Latency and cost evaluation | Planned |
| E7 | Ablation experiments | Planned |

## Detailed Run Record Template

### Experiment ID: [ID]

- Date:
- Status:
- Objective:
- Git commit:
- Python/environment version:
- Dataset version:
- Split manifest:
- Random seed:
- Configuration:
- Hardware:
- Execution command:
- Metrics:
- Output directory:
- Checkpoint:
- Observations:
- Limitations:

## Rules

1. Never invent experimental results.
2. Never evaluate on the test set during model selection.
3. Record seeds and configuration for each training run.
4. Keep raw data unchanged.
5. Preserve checkpoints and experiment logs.
6. Mark experiments completed only after verifying outputs.
