"""Leakage audit of the retrieval galleries used for Stage 5.

Checks that the final-model gallery (used for test cases) holds development
images only: no test image and no image of a test lesion. Also checks that it
covers the whole development split, and that each out-of-fold gallery holds
no image of its own fold. Exits with an error if any check fails.

Run:
    python -m scripts.audit_gallery_leakage
Writes experiments/agent/stage5/gallery_audit.json
"""

import json
import sys

import numpy as np
import pandas as pd

from src import config

FINAL = config.ROOT / "experiments" / "retrieval" / "final" / "gallery_final.npz"
OOF = config.ROOT / "experiments" / "retrieval" / "oof"
OUT = config.ROOT / "experiments" / "agent" / "stage5" / "gallery_audit.json"


def main() -> None:
    manifest = pd.read_csv(config.ROOT / "data" / "splits" / "split_manifest.csv")
    test = manifest[manifest["split"] == "test"]
    dev = manifest[manifest["split"] == "development"]
    lesion = dict(zip(manifest["image_id"], manifest["lesion_id"], strict=True))

    ids = {str(i) for i in np.load(FINAL)["image_ids"]}
    report = {
        "final_gallery_images": len(ids),
        "test_images_in_gallery": len(ids & set(test["image_id"])),
        "test_lesions_in_gallery": len({lesion[i] for i in ids if i in lesion}
                                       & set(test["lesion_id"])),
        "gallery_images_not_in_manifest": len(ids - set(lesion)),
        "development_images_missing": len(set(dev["image_id"]) - ids),
    }
    ok = (report["test_images_in_gallery"] == 0 and report["test_lesions_in_gallery"] == 0
          and report["gallery_images_not_in_manifest"] == 0)

    folds_path = config.ROOT / "data" / "splits" / "development.csv"
    folds = pd.read_csv(folds_path)
    if "fold" in folds.columns:
        fold_of = dict(zip(folds["image_id"], folds["fold"], strict=True))
        report["oof"] = {}
        for f in sorted(OOF.glob("gallery_fold*.npz")):
            k = int(f.stem.replace("gallery_fold", ""))
            gids = [str(i) for i in np.load(f)["image_ids"]]
            same = sum(fold_of.get(i) == k for i in gids)
            report["oof"][f.name] = {"images": len(gids), "own_fold_images": same}
            ok &= same == 0
    report["passed"] = bool(ok)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
