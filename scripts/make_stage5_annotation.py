"""Draw the Stage 5 human annotation sample (prespecified, before labelling).

Claims are sampled per stratum (system x verifier outcome), so that both
verifier-accepted and verifier-rejected claims are labelled. Each claim keeps
its sampling weight (claims in its stratum / claims sampled from it), so that
rates and verifier precision and recall are estimated for all claims, not for
the sample (see scripts/analyse_stage5.py).

Allocation (150 claims, seed fixed):
  B1 (no citations, no verifier score)          30
  B2, B3, B4: verifier-rejected claims           up to 15 each
              verifier-accepted claims           the rest of 40 each
B4 claims are its final claims, after repair and removal.

The sheet is blind: shuffled, no system name or score. The evidence column
lists the package evidence plus any statement the claim cites, merged, so B1
claims (which cite nothing) look the same as the others.

Outputs in experiments/agent/stage5/annotation/:
  pass_a.csv   uid, image_id, text, evidence, support, image_claim, misleading, note
  key.csv      uid -> system, claim number, verifier result, stratum, weight
               (do not open before labelling is complete)

Run (after the Stage 5 run):
    python -m scripts.make_stage5_annotation
Then label:
    python -m scripts.label_claims --stage5
"""

import numpy as np
import pandas as pd

from src import config

RUN = config.ROOT / "experiments" / "agent" / "comparison" / "stage5"
OUT = config.ROOT / "experiments" / "agent" / "stage5" / "annotation"
SEED = 2027
PER_SYSTEM = {"b1": 30, "b2": 40, "b3": 40, "b4": 40}
MAX_REJECTED = 15


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "pass_a.csv").exists():
        raise FileExistsError("The Stage 5 sample exists; it is drawn once and kept.")
    claims = pd.read_csv(RUN / "claims.csv", dtype={"evidence_ids": str})
    claims["evidence_ids"] = claims["evidence_ids"].fillna("")
    claims["verifier"] = np.where(
        claims["system"] == "b1", "none",
        np.where(claims["supported_nli"] == True, "accepted", "rejected"))  # noqa: E712
    rng = np.random.default_rng(SEED)

    parts = []
    for system, n in PER_SYSTEM.items():
        pool = claims[claims["system"] == system]
        if system == "b1":
            plan = {"none": n}
        else:
            n_rej = min(MAX_REJECTED, int((pool["verifier"] == "rejected").sum()))
            plan = {"rejected": n_rej, "accepted": n - n_rej}
        for outcome, k in plan.items():
            stratum = pool[pool["verifier"] == outcome]
            k = min(k, len(stratum))
            if k == 0:
                continue
            pick = stratum.iloc[np.sort(rng.choice(len(stratum), size=k, replace=False))]
            pick = pick.assign(stratum=f"{system}_{outcome}",
                               weight=len(stratum) / k, stratum_size=len(stratum))
            parts.append(pick)
    sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample["uid"] = [f"S{i:04d}" for i in range(1, len(sample) + 1)]

    sample[["uid", "image_id", "text"]].assign(
        evidence=sample["evidence_ids"], support="", image_claim="", misleading="", note=""
    ).to_csv(OUT / "pass_a.csv", index=False)
    sample[["uid", "image_id", "system", "claim", "kind", "verifier", "entailment",
            "stratum", "stratum_size", "weight"]].to_csv(OUT / "key.csv", index=False)
    print(sample.groupby("stratum").agg(sampled=("uid", "size"),
                                        in_stratum=("stratum_size", "first")).to_string())
    print(f"\n{len(sample)} claims | wrote {OUT.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
