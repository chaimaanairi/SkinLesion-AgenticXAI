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