"""Lesion-level overlap: ISIC 2018 Task 3 test set vs HAM10000 (ISIC Archive IDs).

Image similarity cannot detect the same lesion photographed twice. The ISIC
Archive, however, gives every image a lesion identifier (clinical.lesion_id,
"IL_..."). This script fetches it for all 10,015 HAM10000 images and all 1,512
ISIC 2018 test images and compares them.

Checks:
  1. Validation of the archive IDs on HAM10000: images that share a HAM10000
     lesion_id should share one archive lesion_id, and vice versa.
  2. Overlap: ISIC 2018 test images whose archive lesion_id also occurs in
     HAM10000, with the HAM10000 split (development / test) of that lesion.

Pre-specified rule: every ISIC 2018 test image whose lesion occurs in HAM10000
is listed in excluded_images.csv. The primary analysis uses all 1,512 official
images (comparable with the challenge); the sensitivity analysis excludes them.

Metadata is cached in data/external/isic2018/archive_metadata.jsonl, so an
interrupted run resumes where it stopped. Requests are rate-limited.

Run:
    python -m src.data.check_isic2018_lesions
"""

import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from src import config
from src.data.check_isic2018_overlap import IMAGE_DIR, OUTPUT_DIR, load_ground_truth

API = "https://api.isic-archive.com/api/v2/images/{}/"
CACHE = config.ROOT / "data" / "external" / "isic2018" / "archive_metadata.jsonl"
LESION_DIR = OUTPUT_DIR / "lesion_check"
WORKERS = 4
RETRIES = 6
_lock = threading.Lock()


def fetch(image_id: str) -> dict:
    """Archive metadata of one image, with retries and back-off."""
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(API.format(image_id), timeout=30) as response:
                return json.load(response)
        except (OSError, http.client.HTTPException) as error:
            if attempt == RETRIES - 1:
                raise RuntimeError(f"{image_id}: {error}") from error
            time.sleep(2 * 2**attempt)
    raise AssertionError("unreachable")


def load_cache() -> dict:
    cache = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                cache[record["isic_id"]] = record
    return cache


def fetch_all(image_ids, fetcher=fetch) -> dict:
    cache = load_cache()
    missing = [i for i in image_ids if i not in cache]
    print(f"Metadata cached: {len(cache)} | to fetch: {len(missing)}")
    if missing:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("a") as out, ThreadPoolExecutor(WORKERS) as pool:
            futures = {pool.submit(fetcher, i): i for i in missing}
            for done, future in enumerate(as_completed(futures), start=1):
                record = future.result()
                with _lock:
                    out.write(json.dumps(record) + "\n")
                    cache[record["isic_id"]] = record
                if done % 500 == 0:
                    print(f"  fetched {done}/{len(missing)}")
    return cache


def summarise(record: dict, source: str) -> dict:
    clinical = record.get("metadata", {}).get("clinical", {})
    return {
        "image_id": record["isic_id"],
        "source": source,
        "archive_lesion_id": clinical.get("lesion_id"),
        "diagnosis_3": clinical.get("diagnosis_3"),
        "attribution": record.get("attribution"),
    }


def main(fetcher=fetch) -> None:
    if (LESION_DIR / "lesion_overlap.json").exists():
        raise FileExistsError(f"{LESION_DIR / 'lesion_overlap.json'} exists.")

    manifest = pd.read_csv(config.ROOT / "data" / "splits" / "split_manifest.csv")
    labels = load_ground_truth()
    isic_ids = sorted(p.stem for p in IMAGE_DIR.glob("*.jpg"))
    if set(isic_ids) != set(labels["image_id"]):
        raise RuntimeError("ISIC images and ground truth do not match.")

    cache = fetch_all([*manifest["image_id"], *isic_ids], fetcher)
    table = pd.DataFrame(
        [summarise(cache[i], "ham10000") for i in manifest["image_id"]]
        + [summarise(cache[i], "isic2018_test") for i in isic_ids]
    )
    missing = table["archive_lesion_id"].isna()
    if missing.any():
        print(f"WARNING: {int(missing.sum())} images have no archive lesion_id.")

    ham = table[table["source"] == "ham10000"].merge(
        manifest[["image_id", "lesion_id", "dx", "split"]], on="image_id"
    )
    test = table[table["source"] == "isic2018_test"].merge(labels, on="image_id")

    # 1. Validate archive IDs against HAM10000 lesion IDs (one-to-one).
    ham_known = ham.dropna(subset=["archive_lesion_id"])
    per_ham = ham_known.groupby("lesion_id")["archive_lesion_id"].nunique()
    per_archive = ham_known.groupby("archive_lesion_id")["lesion_id"].nunique()
    validation = {
        "ham_images_with_archive_id": int(len(ham_known)),
        "ham_lesions": int(ham["lesion_id"].nunique()),
        "archive_lesions": int(ham_known["archive_lesion_id"].nunique()),
        "ham_lesions_split_across_archive_ids": int((per_ham > 1).sum()),
        "archive_ids_covering_several_ham_lesions": int((per_archive > 1).sum()),
    }

    # 2. Overlap of lesions between the ISIC 2018 test set and HAM10000.
    lesion_split = (
        ham_known.groupby("archive_lesion_id")
        .agg(
            ham_lesion_id=("lesion_id", "first"),
            ham_dx=("dx", "first"),
            ham_splits=("split", lambda s: ",".join(sorted(set(s)))),
            ham_images=("image_id", "count"),
        )
        .reset_index()
    )
    overlap = test.merge(lesion_split, on="archive_lesion_id", how="inner")
    overlap = overlap.rename(columns={"dx": "isic_dx"}).sort_values("image_id")

    results = {
        "source": "ISIC Archive API v2, clinical.lesion_id",
        "isic_test_images": len(test),
        "isic_test_images_with_archive_id": int(
            test["archive_lesion_id"].notna().sum()
        ),
        "isic_test_lesions": int(test["archive_lesion_id"].nunique()),
        "validation_on_ham10000": validation,
        "overlap": {
            "isic_test_images_with_lesion_in_ham": int(len(overlap)),
            "shared_lesions": int(overlap["archive_lesion_id"].nunique()),
            "by_ham_split": overlap["ham_splits"].value_counts().to_dict(),
            "by_isic_class": overlap["isic_dx"].value_counts().to_dict(),
            "same_diagnosis": int((overlap["isic_dx"] == overlap["ham_dx"]).sum()),
        },
        "exclusion_rule": "ISIC 2018 test images whose lesion occurs in HAM10000",
    }

    LESION_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(LESION_DIR / "archive_lesion_ids.csv", index=False)
    overlap.to_csv(LESION_DIR / "lesion_overlap.csv", index=False)
    (LESION_DIR / "lesion_overlap.json").write_text(json.dumps(results, indent=2))
    excluded = OUTPUT_DIR / "excluded_images.csv"
    if excluded.exists():
        raise FileExistsError(f"{excluded} exists; not overwritten.")
    overlap[["image_id"]].to_csv(excluded, index=False)

    v, o = validation, results["overlap"]
    print("\n========== ISIC 2018 vs HAM10000: LESION-LEVEL OVERLAP ==========")
    print("Validation on HAM10000 (archive IDs vs HAM lesion IDs):")
    print(f"  images with archive lesion ID: {v['ham_images_with_archive_id']}/10015")
    print(f"  HAM lesions {v['ham_lesions']} | archive lesions {v['archive_lesions']}")
    print(
        f"  HAM lesions split over several archive IDs: "
        f"{v['ham_lesions_split_across_archive_ids']}"
    )
    print(
        f"  archive IDs covering several HAM lesions:   "
        f"{v['archive_ids_covering_several_ham_lesions']}"
    )
    print(
        f"\nISIC 2018 test: {results['isic_test_images']} images, "
        f"{results['isic_test_lesions']} lesions "
        f"({results['isic_test_images_with_archive_id']} with archive ID)"
    )
    print(
        f"Test images whose lesion also occurs in HAM10000: "
        f"{o['isic_test_images_with_lesion_in_ham']} "
        f"({o['shared_lesions']} lesions)"
    )
    print(f"  by HAM10000 split: {o['by_ham_split']}")
    print(f"  by ISIC class:     {o['by_isic_class']}")
    print(f"  same diagnosis in both: {o['same_diagnosis']}")
    print(
        f"\nWrote {excluded.relative_to(config.ROOT)} "
        f"({len(overlap)} images) and {LESION_DIR.relative_to(config.ROOT)}/"
    )


if __name__ == "__main__":
    main()
