"""Annotation material for the pilot claims (docs/annotation_guidelines.md).

The pilot claims (generator_v1 and generator_v3, development cases) are
labelled before Stage 5 to try the guidelines, fix the verifier threshold once
and measure the verifier on development data.

Writes experiments/agent/pilot/annotation/:
  cases.md              readable case facts and evidence for every pilot case
                        (the material to judge against; no true diagnosis)
  pass_a.csv            claims shuffled, without prompt version or scores
  pass_b.csv            the same claims with what each one cites (fill in
                        only after pass_a.csv is complete)
  explanations.csv      one row per case and prompt version, shuffled
  key.csv               uid -> prompt version, claim number, verifier score
                        (do not open before all labels are final)

Run:
    python -m scripts.make_pilot_annotation
"""

import json
import random

import pandas as pd
import yaml

from src import config
from src.agent.explainer import REFERRAL_POLICY, SYSTEM_FACTS, case_facts

PILOT = config.ROOT / "experiments" / "agent" / "pilot"
OUT = PILOT / "annotation"
EVIDENCE = config.ROOT / "evidence" / "evidence_base.yaml"
PROMPTS = ("generator_v1", "generator_v3")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for f in ("pass_a.csv", "pass_b.csv", "explanations.csv"):
        if (OUT / f).exists():
            raise FileExistsError(f"{OUT / f} exists; it may hold labels. Move it first.")

    statements = {s["id"]: s for s in yaml.safe_load(EVIDENCE.read_text())["statements"]}
    records = {}
    for line in (PILOT / "generator_log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("output") and r["prompt"] in PROMPTS:
            records[(r["image_id"], r["prompt"])] = r  # latest valid per case
    scores = pd.concat(
        [pd.read_csv(PILOT / f"claims_{p}.csv") for p in PROMPTS], ignore_index=True
    ).set_index(["image_id", "prompt", "claim"])

    packages = {}
    claims, expl = [], []
    for (image_id, prompt), r in sorted(records.items()):
        package = packages.setdefault(
            image_id, json.loads((PILOT / "packages" / f"{image_id}.json").read_text()))
        facts = case_facts(package)
        out = r["output"]
        for i, c in enumerate(out["claims"], start=1):
            cited = [f"{k} = {facts[k]}" for k in c["case_fields"] if k in facts]
            cited += [f"{e}: {statements[e]['text'].strip()}"
                      for e in c["evidence_ids"] if e in statements]
            key = (image_id, prompt, i)
            claims.append({
                "image_id": image_id, "prompt": prompt, "claim": i, "text": c["text"],
                "cites": "\n".join(cited),
                "entailment": scores.loc[key, "entailment"] if key in scores.index else None,
                "supported_nli": scores.loc[key, "supported"] if key in scores.index else None,
            })
        expl.append({"image_id": image_id, "prompt": prompt, "summary": out["summary"],
                     "claims": "\n".join(f"{i}. {c['text']}"
                                         for i, c in enumerate(out["claims"], 1)),
                     "uncertainty": out["uncertainty"],
                     "recommendation": out["recommendation"]})

    rng = random.Random(0)
    claims = pd.DataFrame(claims)
    order = list(range(len(claims)))
    rng.shuffle(order)
    claims = claims.iloc[order].reset_index(drop=True)
    claims["uid"] = [f"C{i:04d}" for i in range(1, len(claims) + 1)]
    claims[["uid", "image_id", "text"]].assign(
        support="", image_claim="", misleading="", note=""
    ).to_csv(OUT / "pass_a.csv", index=False)
    claims[["uid", "image_id", "text", "cites"]].assign(
        citation_support="", note=""
    ).to_csv(OUT / "pass_b.csv", index=False)

    expl = pd.DataFrame(expl).sample(frac=1, random_state=0).reset_index(drop=True)
    expl["uid"] = [f"E{i:03d}" for i in range(1, len(expl) + 1)]
    expl[["uid", "image_id", "summary", "claims", "uncertainty", "recommendation"]].assign(
        states_confidence="", states_disagreement="", states_alternative="",
        recommendation_correct="", note=""
    ).to_csv(OUT / "explanations.csv", index=False)

    key = pd.concat([
        claims[["uid", "image_id", "prompt", "claim", "entailment", "supported_nli"]],
        expl[["uid", "image_id", "prompt"]],
    ], ignore_index=True)
    key.to_csv(OUT / "key.csv", index=False)

    lines = ["# Pilot cases: material for annotation", "",
             "Model outputs and evidence offered for each case. The true diagnosis "
             "is not shown.", "", "## System facts", ""]
    lines += [f"- `{k}`: {v}" for k, v in SYSTEM_FACTS.items()]
    lines += ["", "## Referral policy", "", REFERRAL_POLICY]
    for image_id, package in sorted(packages.items()):
        facts = case_facts(package)
        lines += ["", f"## {image_id}", ""]
        lines += [f"- `{k}` = {v}" for k, v in facts.items() if not k.startswith("system.")]
        lines += ["", "Evidence offered:", ""]
        lines += [f"- **{e}**: {statements[e]['text'].strip()}"
                  for e in package["evidence_ids"] if e in statements]
    (OUT / "cases.md").write_text("\n".join(lines) + "\n")

    print(f"Claims: {len(claims)} | explanations: {len(expl)} | cases: {len(packages)}")
    print(f"Wrote {OUT.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
