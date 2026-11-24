"""Refined overlap audit: ISIC 2018 Task 3 test set vs HAM10000.

The first audit (check_isic2018_overlap.py) used a 64-bit dHash. On dermoscopy
images that hash is too coarse: most lesions are a dark, roughly central blob on
skin, so unrelated images often share the same 64 bits (the same happened in the
HAM10000 duplicate check, where all 44 pairs at distance 0 were false alarms).

This audit uses two finer measures, computed for every ISIC image against all
10,015 HAM10000 images:
  - 256-bit dHash (17x16 grey-scale): four times finer than the first audit.
  - Thumbnail correlation: Pearson correlation of 32x32 grey-scale images.
    Near-identical images (same photo, re-encoded or resized) score close to 1.

Calibration: the same measures are computed for HAM10000 image pairs that share
a lesion_id (different photographs of the same lesion) and for random pairs of
different lesions. This shows what "same lesion" and "unrelated" look like.

Review: pairs with thumbnail correlation >= REVIEW_CORRELATION or 256-bit dHash
distance <= REVIEW_DHASH256 are written to contact sheets (at most MAX_REVIEW,
most similar first) for visual review.

Limitation: different photographs of the same lesion can look different enough
to escape both measures. Without lesion IDs for the ISIC 2018 test images, this
audit can rule out duplicated images, not shared lesions.

Run:
    python -m src.data.check_isic2018_overlap_refined
"""

import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src import config
from src.data.check_isic2018_overlap import (
    IMAGE_DIR,
    OUTPUT_DIR,
    SHEET_PAIRS,
    THUMB,
    load_ground_truth,
)
from src.data.datasets import build_image_index

REFINED_DIR = OUTPUT_DIR / "refined"
REVIEW_CORRELATION = 0.95
REVIEW_DHASH256 = 40
MAX_REVIEW = 120
N_RANDOM_PAIRS = 5000
SEED = 42


def features(path):
    """256-bit dHash (as 32 bytes) and a normalised 32x32 grey thumbnail."""
    with Image.open(path) as image:
        grey = image.convert("L")
        small = np.asarray(
            grey.resize((17, 16), Image.Resampling.LANCZOS), dtype=np.int16
        )
        thumb = np.asarray(
            grey.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64
        ).ravel()
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    thumb = thumb - thumb.mean()
    norm = np.linalg.norm(thumb)
    return np.packbits(bits), thumb / norm if norm > 0 else thumb


def contact_sheets_to(out_dir, pairs, isic_paths, ham_paths) -> list[str]:
    """Side-by-side thumbnails (left: ISIC 2018, right: HAM10000)."""
    written = []
    for start in range(0, len(pairs), SHEET_PAIRS):
        chunk = pairs.iloc[start : start + SHEET_PAIRS]
        sheet = Image.new("RGB", (2 * THUMB + 30, len(chunk) * (THUMB + 30)), "white")
        draw = ImageDraw.Draw(sheet)
        for row, pair in enumerate(chunk.itertuples()):
            top = row * (THUMB + 30)
            for col, path in enumerate(
                (isic_paths[pair.isic_image_id], ham_paths[pair.ham_image_id])
            ):
                with Image.open(path) as image:
                    thumb = image.convert("RGB")
                    thumb.thumbnail((THUMB, THUMB))
                sheet.paste(thumb, (col * (THUMB + 30), top + 20))
            draw.text(
                (2, top + 4),
                f"{pair.isic_image_id} ({pair.isic_dx}) vs {pair.ham_image_id} "
                f"({pair.ham_dx}, {pair.ham_split})  r={pair.max_correlation:.3f}",
                fill="black",
            )
        name = f"review_{start // SHEET_PAIRS + 1:02d}.png"
        sheet.save(out_dir / name)
        written.append(name)
    return written


def compute(paths: dict):
    ids = list(paths)
    hashes, thumbs = zip(*(features(paths[i]) for i in ids), strict=True)
    return ids, np.stack(hashes), np.stack(thumbs)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamming distances between rows of a (n, 32) and b (m, 32) bit arrays."""
    out = np.empty((len(a), len(b)), dtype=np.int16)
    for i, row in enumerate(a):
        out[i] = np.unpackbits(np.bitwise_xor(b, row), axis=1).sum(axis=1)
    return out


def calibration(ham_ids, ham_hash, ham_thumb, lesion_of):
    """Similarity of same-lesion pairs vs random different-lesion pairs."""
    position = {image_id: k for k, image_id in enumerate(ham_ids)}
    groups = pd.Series(ham_ids).groupby([lesion_of[i] for i in ham_ids]).apply(list)
    same = [
        (position[a], position[b])
        for members in groups
        if len(members) > 1
        for k, a in enumerate(members)
        for b in members[k + 1 :]
    ]
    rng = np.random.default_rng(SEED)
    random_pairs = []
    while len(random_pairs) < N_RANDOM_PAIRS:
        a, b = rng.integers(0, len(ham_ids), 2)
        if lesion_of[ham_ids[a]] != lesion_of[ham_ids[b]]:
            random_pairs.append((a, b))

    def describe(pairs):
        a, b = np.array(pairs).T
        corr = (ham_thumb[a] * ham_thumb[b]).sum(axis=1)
        dist = np.unpackbits(np.bitwise_xor(ham_hash[a], ham_hash[b]), axis=1).sum(1)
        q = [5, 25, 50, 75, 95]
        return {
            "n_pairs": len(pairs),
            "correlation_percentiles": dict(
                zip(q, np.percentile(corr, q).round(3).tolist(), strict=True)
            ),
            "dhash256_percentiles": dict(
                zip(q, np.percentile(dist, q).round(1).tolist(), strict=True)
            ),
        }

    return {"same_lesion": describe(same), "different_lesions": describe(random_pairs)}


def main() -> None:
    if (REFINED_DIR / "refined_audit.json").exists():
        raise FileExistsError(f"{REFINED_DIR / 'refined_audit.json'} exists.")

    labels = load_ground_truth()
    isic_dx = dict(zip(labels["image_id"], labels["dx"], strict=True))
    isic_paths = {p.stem: p for p in sorted(IMAGE_DIR.glob("*.jpg"))}
    ham_paths = build_image_index(config.RAW_DIR)
    meta = pd.read_csv(config.ROOT / "data" / "splits" / "split_manifest.csv")
    ham_dx = dict(zip(meta["image_id"], meta["dx"], strict=True))
    ham_split = dict(zip(meta["image_id"], meta["split"], strict=True))
    lesion_of = dict(zip(meta["image_id"], meta["lesion_id"], strict=True))

    print("Computing features for 10,015 HAM10000 images ...")
    ham_ids, ham_hash, ham_thumb = compute(ham_paths)
    print("Computing features for 1,512 ISIC 2018 images ...")
    isic_ids, isic_hash, isic_thumb = compute(isic_paths)

    print("Comparing every ISIC image with every HAM10000 image ...")
    corr = isic_thumb @ ham_thumb.T
    dist = hamming(isic_hash, ham_hash)

    rows = []
    for k, image_id in enumerate(isic_ids):
        best_c, best_d = int(corr[k].argmax()), int(dist[k].argmin())
        rows.append(
            {
                "isic_image_id": image_id,
                "isic_dx": isic_dx[image_id],
                "corr_ham_image_id": ham_ids[best_c],
                "max_correlation": float(corr[k, best_c]),
                "dhash_ham_image_id": ham_ids[best_d],
                "min_dhash256": int(dist[k, best_d]),
            }
        )
    nearest = pd.DataFrame(rows)

    flagged = nearest[
        (nearest["max_correlation"] >= REVIEW_CORRELATION)
        | (nearest["min_dhash256"] <= REVIEW_DHASH256)
    ].copy()
    # Pair for review: the HAM image chosen by correlation (finer measure).
    flagged["ham_image_id"] = flagged["corr_ham_image_id"]
    flagged["ham_dx"] = flagged["ham_image_id"].map(ham_dx)
    flagged["ham_split"] = flagged["ham_image_id"].map(ham_split)
    flagged["hamming_distance"] = flagged["min_dhash256"]
    flagged = flagged.sort_values("max_correlation", ascending=False)

    REFINED_DIR.mkdir(parents=True, exist_ok=True)
    nearest.to_csv(REFINED_DIR / "nearest_refined.csv", index=False)
    flagged.to_csv(REFINED_DIR / "review_candidates.csv", index=False)
    sheets = contact_sheets_to(
        REFINED_DIR, flagged.head(MAX_REVIEW), isic_paths, ham_paths
    )

    calib = calibration(ham_ids, ham_hash, ham_thumb, lesion_of)
    thresholds = (0.90, 0.95, 0.97, 0.98, 0.99)
    audit = {
        "method": {
            "dhash": "256-bit (17x16 grey-scale, LANCZOS)",
            "correlation": "Pearson correlation of 32x32 grey-scale thumbnails",
            "review_rule": f"corr >= {REVIEW_CORRELATION} or dHash256 <= "
            f"{REVIEW_DHASH256}; at most {MAX_REVIEW} pairs shown",
        },
        "isic_max_correlation_counts": {
            f"ge_{t}": int((nearest["max_correlation"] >= t).sum()) for t in thresholds
        },
        "isic_max_correlation_percentiles": dict(
            zip(
                [5, 25, 50, 75, 95, 99],
                np.percentile(nearest["max_correlation"], [5, 25, 50, 75, 95, 99])
                .round(3)
                .tolist(),
                strict=True,
            )
        ),
        "isic_min_dhash256_counts": {
            f"le_{d}": int((nearest["min_dhash256"] <= d).sum())
            for d in (10, 20, 30, 40, 60)
        },
        "ham_calibration": calib,
        "n_flagged": int(len(flagged)),
        "flagged_same_diagnosis": int((flagged["isic_dx"] == flagged["ham_dx"]).sum()),
        "review_sheets": sheets,
    }
    (REFINED_DIR / "refined_audit.json").write_text(json.dumps(audit, indent=2))

    print("\n========== REFINED OVERLAP AUDIT ==========")
    print("HAM10000 calibration (thumbnail correlation percentiles 5/25/50/75/95):")
    for name in ("same_lesion", "different_lesions"):
        c = calib[name]
        print(
            f"  {name:18s} n={c['n_pairs']:5d}  "
            f"{list(c['correlation_percentiles'].values())}"
        )
    print("  (256-bit dHash percentiles)")
    for name in ("same_lesion", "different_lesions"):
        c = calib[name]
        print(f"  {name:18s}          {list(c['dhash256_percentiles'].values())}")
    print("\nISIC 2018: highest correlation with any HAM10000 image")
    print(
        f"  percentiles 5/25/50/75/95/99: "
        f"{list(audit['isic_max_correlation_percentiles'].values())}"
    )
    for k, v in audit["isic_max_correlation_counts"].items():
        print(f"  corr {k:8s} {v}")
    print("ISIC 2018: smallest 256-bit dHash distance to any HAM10000 image")
    for k, v in audit["isic_min_dhash256_counts"].items():
        print(f"  dist {k:8s} {v}")
    print(
        f"\nFlagged for review: {len(flagged)} "
        f"(same diagnosis as the HAM match: {audit['flagged_same_diagnosis']})"
    )
    if len(flagged):
        cols = [
            "isic_image_id",
            "isic_dx",
            "ham_image_id",
            "ham_dx",
            "ham_split",
            "max_correlation",
            "min_dhash256",
        ]
        print(flagged[cols].head(20).to_string(index=False))
    print(f"\nReview sheets: {len(sheets)} in {REFINED_DIR}")


if __name__ == "__main__":
    main()
