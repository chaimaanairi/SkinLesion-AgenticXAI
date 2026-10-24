
# SkinLesion-AgenticXAI — Research Methodology

## 1. Research Objective

Develop and evaluate an explainable agentic AI framework
for skin lesion classification using pretrained XceptionNet
and ViT-B/16 models.

The central research question is:

Does agentic evidence verification improve the reliability
of explanations compared with conventional LLM approaches?

## 2. Dataset

- Dataset: HAM10000
- Source: Kaggle (kmader/skin-cancer-mnist-ham10000)
- Dataset version: 2
- Images: 10,015
- Unique lesions: 7,470
- Diagnostic classes: 7

Dataset files are preserved in `data/raw/`.

## 3. Dataset Inspection

Completed: Phase 1 — Task 2.

Verified findings:

- Seven diagnostic classes
- 10,015 unique image identifiers
- 7,470 unique lesions
- 1,956 multi-image lesions
- 4,501 images belonging to multi-image lesions
- 44.94% of images belong to multi-image lesions
- No duplicate image identifiers
- No conflicting diagnoses within lesion groups

Missing metadata:

- Age: 57 missing values
- Sex: 57 unknown values
- Localization: 234 unknown values
- Age equal to zero: 39 records flagged for review

Generated reports: `docs/data_audit/`.

## 4. Data Quality Assessment

Status: Planned.

Tasks:

- Validate JPEG readability.
- Detect exact duplicate image contents.
- Investigate suspicious duplicates.
- Analyze diagnostic class imbalance.
- Document data-quality limitations.

## 5. Dataset Splitting

Status: Planned.

- Fixed development/test split: approximately 80/20
- Grouping variable: `lesion_id`
- Five group-aware cross-validation folds
- Fixed random seeds
- No shared lesion IDs across partitions
- Held-out test set excluded from model selection

## 6. Classification Models

Status: Planned.

Architectures:

- XceptionNet
- ViT-B/16

Training approach: transfer learning.

Evaluation metrics:

- Accuracy
- Macro precision
- Macro recall
- Macro F1
- Balanced accuracy
- Per-class recall
- Confusion matrices

## 7. Explainability

Status: Planned.

- Grad-CAM for XceptionNet
- Compatible ViT attribution
- Attribution sanity checks
- Model agreement analysis

## 8. Agentic AI Framework

Status: Planned.

The agent will use bounded tool access to:

1. Retrieve classifier predictions.
2. Examine model agreement.
3. Access attribution outputs.
4. Retrieve supporting evidence.
5. Generate structured explanations.
6. Verify evidence support.
7. Revise once or abstain when necessary.

## 9. Experimental Comparison

Status: Planned.

Three systems:

- B0: Minimal LLM
- B1: Evidence-grounded LLM
- Ours: Agentic evidence-verification workflow

Primary evaluation:

- Unsupported claim rate
- Evidence attribution accuracy
- Verification performance
- Explanation consistency
- Abstention rate
- Latency and token/API cost

## 10. Reproducibility

Every experiment must record:

- Experiment ID
- Configuration
- Random seed
- Dataset split
- Model architecture
- Software environment
- Evaluation metrics
- Checkpoint location
- Execution status

This document will be updated as experiments are completed.
