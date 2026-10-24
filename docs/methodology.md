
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

## Data Quality Assessment

The HAM10000 dataset underwent an image-level integrity assessment before dataset partitioning.

All 10,015 JPEG images were successfully decoded, and no unreadable images or unexpected image formats were detected.

SHA-256 hashing identified four records belonging to exact duplicate-image groups. No exact duplicate group spanned multiple lesion identifiers. The duplicate records will be retained in the original dataset, and their relationships will be documented before model development.

The diagnostic class distribution was highly imbalanced. Melanocytic nevi accounted for 66.95% of the images, whereas dermatofibroma accounted for 1.15%. Consequently, classification performance will be evaluated using macro-averaged metrics, balanced accuracy, and per-class recall in addition to overall accuracy.

These checks identify byte-identical files but do not establish the absence of visually near-duplicate images with different encodings or crops. Lesion-level grouping will be used to prevent images of the same recorded lesion from crossing dataset partitions.


### 1 Image integrity

All 10,015 images were fully decoded. No unreadable files or unexpected
formats were found (all JPEG).

### 2 Exact duplicates

SHA-256 hashing identified 2 pairs of byte-identical images (4 records).
Both pairs belong to the same lesion, so lesion-level splitting keeps each
pair within one partition. No exact duplicate spans multiple lesion IDs.
The records are retained.

### 3 Near duplicates

Byte hashing cannot detect re-encoded or edited copies, so a perceptual
screening was added:

- Method: 64-bit difference hash (dHash), Hamming distance <= 4,
  all 50,145,105 image pairs compared.
- Result: 17,272 cross-lesion candidate pairs; 8,590 of them have
  different diagnoses, indicating mostly false positives.
- The 44 cross-lesion pairs with distance 0 were inspected visually.
  All showed different lesions (different shape, colour, hair and skin
  texture) that only share a similar overall layout: a central lesion,
  surrounding skin and the circular dermatoscope vignette.
- Decision: no additional grouping; the split uses `lesion_id`.
- Limitation: this screening reduces, but cannot rule out, residual
  near-duplication.

### 4 Class imbalance

The class distribution is highly imbalanced: melanocytic nevi account for
66.95% of images and dermatofibroma for 1.15% (about 58:1). A classifier
that always predicts "nv" would reach about 67% accuracy. Performance is
therefore evaluated with macro-averaged metrics, balanced accuracy,
per-class recall and melanoma recall, in addition to overall accuracy,
and training uses class weights computed from the training data only.

Generated reports: `docs/data_audit/`.

## Duplicate screening (Phase 1, Task 3)
- Exact duplicates (SHA-256): 2 pairs, both within the same lesion; 0 across lesions.
- Near duplicates (64-bit dHash, Hamming distance <= 4): 17,272 cross-lesion candidates.
  The 44 pairs at distance 0 were inspected visually: all are different lesions that
  share a similar layout (central lesion, dermatoscope vignette). No true duplicates found.
- Decision: split by lesion_id without additional grouping.

### Perceptual Near-Duplicate Screening

A supplementary near-duplicate analysis was conducted using 64-bit difference hashing (dHash) with a maximum Hamming distance of four. All 50,145,105 unique image pairs were evaluated, producing 17,272 cross-lesion similarity candidates.

Among these, 44 pairs had a Hamming distance of zero. An initial visual screening of these 44 pairs did not identify obvious duplicate photographs, despite identical dHash fingerprints. This demonstrates that dHash collisions can occur between visually different dermoscopic images.

No images were excluded or lesion identifiers merged on the basis of perceptual hashing alone. The remaining candidate pairs were not exhaustively reviewed, and undetected cross-lesion near-duplicates remain a potential limitation. Subsequent dataset partitioning will preserve lesion-level grouping to prevent known same-lesion images from crossing data partitions.

### Development and Held-Out Test Partitioning

HAM10000 was partitioned using stratified group-aware splitting with `lesion_id` as the grouping variable and `dx` as the stratification target. `StratifiedGroupKFold` was configured with five folds, shuffling enabled, and random seed 42. Fold 0 was designated as the held-out test partition.

The resulting development set contained 8,011 images (79.99%), and the test set contained 2,004 images (20.01%). All seven diagnostic classes were represented in both partitions, and no lesion identifiers overlapped between development and test.

The held-out test partition was fixed before model training and will not be used for hyperparameter tuning, cross-validation, or model selection. This lesion-level grouping prevents photographs sharing a recorded lesion ID from crossing partitions, although unidentified cross-lesion duplicates remain a potential limitation.

### Five-Fold Group-Aware Cross-Validation

Five-fold stratified group-aware cross-validation was configured exclusively on the fixed HAM10000 development partition (8,011 images). The held-out test partition (2,004 images) was excluded from cross-validation and model selection.

`StratifiedGroupKFold` was configured with five folds, shuffling enabled, and random seed 42. Diagnostic labels (`dx`) were used for approximate class stratification, and lesion identifiers (`lesion_id`) were used to enforce group separation.

For each fold, four partitions are used for training and the remaining partition for validation. Every development image is assigned to exactly one validation fold, and all images belonging to the same recorded lesion remain in that fold.

The fold assignments are persisted as CSV manifests and will be reused unchanged for both Xception and ViT experiments, enabling paired comparisons under identical data partitions.

Class proportions are approximately preserved where group constraints permit. Fold-specific preprocessing statistics, class weights, and training augmentations will be derived exclusively from each fold's training partition.

### Cross-validation folds (Phase 1 — Task 5)

- Method: StratifiedGroupKFold (5 folds, shuffle, seed 42) on the 8,011
  development images; groups = lesion_id, stratified by dx.
- Validation fold sizes: 1,602–1,603 images (20.0% each); training: 6,408–6,409.
- Every lesion belongs to exactly one fold; 0 shared lesions between training
  and validation in every round; all 7 classes present in every fold.
- The 2,004 held-out test images are excluded from cross-validation.
- Manifests: data/splits/cv/ (cv_manifest.csv, cv_summary.json,
  fold_k_train.csv and fold_k_val.csv for k = 0–4).

  ### Preprocessing (Phase 1 — Task 6)
- Both models use timm and the evaluation preprocessing of their pretrained weights
  (`resolve_model_data_config` + `create_transform(is_training=False)`).
- Xception (legacy_xception.tf_in1k): 299x299, bicubic, mean/std 0.5, crop_pct 0.8975.
- ViT-B/16 (vit_base_patch16_224.augreg2_in21k_ft_in1k): 224x224, bicubic,
  mean/std 0.5, crop_pct 0.9.
- Shorter side resized, then centre crop (no aspect-ratio distortion);
  EXIF orientation corrected and images converted to RGB.

  ### Model-Specific Image Preprocessing

Two pretrained image-classification architectures were selected: original Xception (`legacy_xception.tf_in1k`) and ViT-B/16 (`vit_base_patch16_224.augreg2_in21k_ft_in1k`), both implemented using `timm`.

Deterministic preprocessing was constructed from each architecture's model-specific data configuration. Xception uses 299 × 299 input images with bicubic interpolation, center cropping (`crop_pct = 0.8975`), and channel-wise normalization with mean and standard deviation of 0.5. ViT-B/16 uses 224 × 224 input images, bicubic interpolation, center cropping (`crop_pct = 0.9`), and the same normalization values.

Image orientation is corrected using EXIF metadata when applicable, and images are converted to RGB before tensor conversion.

The preprocessing pipelines were verified using 13 automated tests covering output dimensions, tensor data types, finite values, deterministic behavior, grayscale compatibility, and input validation.

Random data augmentation is excluded from validation and test preprocessing and will be implemented separately for training.

### Training augmentation (Phase 1 — Task 7)
- Training only: horizontal/vertical flips (p=0.5), RandomAffine (rotation ±10°,
  translation ±5%, scale 0.9–1.1, grey fill), ColorJitter (brightness, contrast,
  saturation ±10%), followed by the model's evaluation preprocessing.
- Validation and test: evaluation preprocessing only (deterministic).
- Visual check: outputs/figures/augmentation_xception.png and augmentation_vit.png.

### Pilot Training and Computational Feasibility

Initial transfer-learning experiments were conducted on an Apple Silicon MacBook Pro using the PyTorch MPS backend. Original Xception and ViT-B/16 were each trained for three epochs on HAM10000 cross-validation Fold 0, consisting of 6,408 training images and 1,603 validation images.

Xception was trained with a batch size of 32 and four data-loading workers; ViT-B/16 used a batch size of 8 and two workers. Both models underwent one classifier-only warm-up epoch followed by two epochs of full-network fine-tuning.

Measured full-network training throughput averaged approximately 23.0 images per second for Xception and 16.3 images per second for ViT-B/16, excluding validation and checkpoint-writing time. Both configurations completed successfully without reported out-of-memory errors.

These results establish feasible baseline configurations for subsequent five-fold cross-validation. Because batch sizes and worker configurations differed, the throughput measurements should not be interpreted as an architecture-controlled speed comparison.