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
