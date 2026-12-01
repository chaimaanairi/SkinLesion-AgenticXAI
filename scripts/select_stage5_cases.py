"""Select the Stage 5 cases from the HAM10000 test split (option A).

Selection uses only the true diagnosis and the lesion ID, never a model
output, so no model is run on test images to choose cases. One image per
lesion (seeded draw), then a fixed number of lesions per diagnosis. Melanoma
and the malignant classes are over-represented relative to HAM10000 so that
the explanations of high-risk decisions can be evaluated.

The allocation and seed are fixed here, before any Stage 5 output exists.
The script refuses to overwrite an existing selection.

Outputs in experiments/agent/stage5/:
  cases.csv       image_id, lesion_id, dx (for analysis only)
  case_ids.txt    image IDs only (the input to package building and the run;
                  the generator never sees the diagnosis)
  selection.json  allocation, seed, counts and a hash of case_ids.txt

Run:
    python -m scripts.select_stage5_cases
"""

import hashlib
import json

import numpy as np
import pandas as pd

from src import config

OUT = config.ROOT / "experiments" / "agent" / "stage5"
SEED = 2026
ALLOCATION = {"mel": 50, "nv": 50, "bkl": 30, "bcc": 25, "akiec": 20, "vasc": 13, "df": 12}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "cases.csv").exists():
        raise FileExistsError("Stage 5 selection exists; it is frozen and is not redrawn.")

    manifest = pd.read_csv(config.ROOT / "data" / "splits" / "split_manifest.csv")
    test = manifest[manifest["split"] == "test"]
    rng = np.random.default_rng(SEED)

    # one image per lesion
    order = rng.permutation(len(test))
    per_lesion = test.sort_values("image_id").iloc[order].drop_duplicates("lesion_id")
    rows, counts = [], {}
    for dx, n in ALLOCATION.items():
        pool = per_lesion[per_lesion["dx"] == dx].sort_values("lesion_id")
        take = min(n, len(pool))
        idx = rng.choice(len(pool), size=take, replace=False)
        rows.append(pool.iloc[np.sort(idx)])
        counts[dx] = {"target": n, "selected": int(take), "available_lesions": len(pool)}
    cases = pd.concat(rows).sort_values("image_id")[["image_id", "lesion_id", "dx"]]

    assert cases["lesion_id"].is_unique and cases["image_id"].is_unique
    assert set(cases["image_id"]) <= set(test["image_id"])

    cases.to_csv(OUT / "cases.csv", index=False)
    ids = "\n".join(cases["image_id"]) + "\n"
    (OUT / "case_ids.txt").write_text(ids)
    info = {
        "source": "data/splits/split_manifest.csv, split == test",
        "rule": "one image per lesion (seeded), fixed lesions per diagnosis",
        "seed": SEED,
        "allocation": counts,
        "n_cases": len(cases),
        "case_ids_sha256": hashlib.sha256(ids.encode()).hexdigest(),
    }
    (OUT / "selection.json").write_text(json.dumps(info, indent=2))
    for dx, c in counts.items():
        print(f"{dx:6s} {c['selected']:3d} / {c['target']:3d}  (lesions available: {c['available_lesions']})")
    print(f"Total {len(cases)} cases | sha256 {info['case_ids_sha256'][:12]}")
    print(f"Wrote {OUT.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
