"""Verify the pilot explanations claim by claim (Stage 4).

Reads the latest pilot explanation of each image from
experiments/agent/pilot/generator_log.jsonl and its case package, runs the
NLI verifier (src/agent/verifier.py), and writes one row per claim to
experiments/agent/pilot/claims.csv.

The CSV doubles as an annotation sheet: the column human_label is left empty
for a person to fill in (supported / unsupported / partly), without looking
at the verifier's scores first. Those labels are the reference standard.

Run:
    python -m scripts.run_verifier_pilot --device mps
"""

import argparse
import json

import pandas as pd
import yaml

from src import config
from src.agent.explainer import GENERATOR
from src.agent.verifier import NLI_MODEL, Verifier

PILOT = config.ROOT / "experiments" / "agent" / "pilot"
EVIDENCE = config.ROOT / "evidence" / "evidence_base.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify pilot explanations.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", default=NLI_MODEL)
    parser.add_argument("--prompt", default=GENERATOR["prompt"])
    args = parser.parse_args()

    records = {}
    for line in (PILOT / "generator_log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("output") and r["prompt"] == args.prompt:
            records[r["image_id"]] = r  # latest valid output per image
    results_file = PILOT / f"pilot_results_{args.prompt}.csv"
    if not results_file.exists():  # first pilot run, before files were named by prompt
        results_file = PILOT / "pilot_results.csv"
    results = pd.read_csv(results_file).set_index("image_id")
    statements = {s["id"]: s for s in yaml.safe_load(EVIDENCE.read_text())["statements"]}
    verifier = Verifier(device=args.device, model=args.model)

    rows = []
    for image_id, record in records.items():
        package = json.loads((PILOT / "packages" / f"{image_id}.json").read_text())
        for row in verifier.verify(record["output"], package, statements):
            rows.append({
                "image_id": image_id,
                "stratum": results.loc[image_id, "stratum"]
                if image_id in results.index else None,
                "prompt": record["prompt"],
                "generator": record["model_requested"],
                "verifier": verifier.model_id,
                **row,
                "human_label": "",
                "human_note": "",
            })
    table = pd.DataFrame(rows)
    out = PILOT / f"claims_{args.prompt}.csv"
    table.to_csv(out, index=False)

    print(f"Explanations: {len(records)} | claims: {len(table)}")
    print(f"Supported by the verifier (entailment >= {verifier.threshold}): "
          f"{table['supported'].mean():.1%}")
    print("\nBy claim kind:")
    print(table.groupby("kind")["supported"].agg(["count", "mean"]).round(2).to_string())
    print("\nClaims the verifier did not accept:")
    for r in table[~table["supported"]].itertuples():
        print(f"\n[{r.image_id} #{r.claim} {r.kind} entail={r.entailment:.2f}]")
        print(f"  CLAIM:   {r.text}")
        print(f"  CITES:   {r.premise[:300]}")
    print(f"\nWrote {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
