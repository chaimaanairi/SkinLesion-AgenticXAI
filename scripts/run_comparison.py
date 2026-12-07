"""Run the four Stage 5 systems (B1-B4) on a set of cases.

For every case and system, the final explanation is stored in results.jsonl;
every LLM call is logged in log.jsonl. Reruns skip what is already done, and
the run stops at a daily quota error.

Outputs in experiments/agent/comparison/<name>/:
  results.jsonl          one record per case and system
  claims.csv             one row per final claim, with system, checks and
                         verifier scores (B2-B4 have citations; B1 does not)
  annotation_sheet.csv   the same claims, shuffled, without system or scores,
                         for blind human labelling
  annotation_key.csv     claim uid -> system (kept away from annotators)

Case packages are read from --packages (one JSON per image, built out of fold).
Test images must not be used before the frozen Stage 5 run.

Run:
    python -m scripts.run_comparison --name pilot \\
        --packages experiments/agent/pilot/packages --device cpu
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import pandas as pd

from src import config
from src.agent.agent import run_full_agent
from src.agent.checks import check
from src.agent.explainer import Generator, sha
from src.agent.variants import VARIANTS
from src.agent.verifier import THRESHOLD, VERIFIER_VERSION, Verifier

OUT = config.ROOT / "experiments" / "agent" / "comparison"


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5 comparison B1-B4.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--packages", required=True)
    parser.add_argument("--variants", nargs="+", default=["b1", "b2", "b3", "b4"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="first N cases only")
    args = parser.parse_args()

    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.jsonl"
    packages = {p.stem: json.loads(p.read_text())
                for p in sorted(Path(args.packages).glob("*.json"))}
    ids = list(packages)[: args.limit] if args.limit else list(packages)
    generators = {v: Generator(VARIANTS[v], log_path=out / "log.jsonl")
                  for v in ("b1", "b2", "b3")}
    b4_gen = Generator(VARIANTS["b4"], log_path=out / "log.jsonl")
    verifier = Verifier(device=args.device)
    statements = b4_gen.statements

    # The run configuration is written on the first run and must be identical
    # on every rerun, so a run cannot change model, prompts, evidence or
    # verifier half-way. Stage 5 runs also require the frozen evidence base.
    evidence_text = (config.ROOT / "evidence" / "evidence_base.yaml").read_text()
    run_config = {
        "provider": b4_gen.settings["provider"],
        "model": b4_gen.settings["model"],
        "temperature": b4_gen.settings["temperature"],
        "effort": b4_gen.settings.get("effort"),
        "max_output_tokens": b4_gen.settings["max_output_tokens"],
        "prompts": {v: g.settings["prompt"] for v, g in {**generators, "b4": b4_gen}.items()},
        "prompt_sha": {v: sha(g.prompt) for v, g in {**generators, "b4": b4_gen}.items()},
        "repair_prompt_sha": sha(b4_gen.repair_prompt),
        "evidence_version": b4_gen.evidence["version"],
        "evidence_frozen": bool(b4_gen.evidence.get("frozen")),
        "evidence_sha256": hashlib.sha256(evidence_text.encode()).hexdigest(),
        "verifier": {"model": verifier.model_id, "version": VERIFIER_VERSION,
                     "threshold": THRESHOLD},
        "variants": args.variants,
        "cases_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
    }
    if args.name.startswith("stage5") and not run_config["evidence_frozen"]:
        raise SystemExit("Stage 5 needs the frozen evidence base (scripts.freeze_evidence).")
    cfg_path = out / "run_config.json"
    if cfg_path.exists():
        saved = json.loads(cfg_path.read_text())
        if saved != run_config:
            diff = [k for k in run_config if saved.get(k) != run_config[k]]
            raise SystemExit(f"Run configuration changed ({diff}); start a new --name.")
    else:
        cfg_path.write_text(json.dumps(run_config, indent=2))

    done = {(r["image_id"], r["variant"]): r for r in load(results_path)}
    print(f"Cases: {len(ids)} | already done: {len(done)} case-system pairs")

    def save(record):
        done[(record["image_id"], record["variant"])] = record
        with results_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")

    stop, consecutive_errors = False, 0
    for image_id in ids:
        package = packages[image_id]
        for v in args.variants:
            if stop or (image_id, v) in done:
                continue
            if v == "b4":
                draft = done.get((image_id, "b3"))
                if draft is None:
                    continue  # B4 needs the B3 draft of the same case
                agent = run_full_agent(draft["record"], package, b4_gen, verifier)
                error = agent.get("error")
                if not error:
                    save({"image_id": image_id, "variant": "b4",
                          "output": agent["final"], "agent": agent})
            else:
                record = generators[v].generate(package, source="comparison")
                error = record.get("error")
                if not error:
                    save({"image_id": image_id, "variant": v,
                          "output": record["output"], "record": record})
            status = "ok" if not error else "ERROR " + error[:120]
            print(f"{image_id} {v} {status}")
            consecutive_errors = consecutive_errors + 1 if error else 0
            if error and ("PerDay" in error or consecutive_errors >= 3):
                print("\nStopping (quota, spend limit or repeated errors). "
                      "Rerun later; done pairs are skipped.")
                stop = True

    rows = []
    for (image_id, v), r in sorted(done.items()):
        package, output = packages.get(image_id), r["output"]
        if package is None:
            continue
        scores = {}
        if v != "b1":
            offered = generators["b2"].offered(package) if v == "b2" else None
            result = check(output, package, statements, offered)
            for e in result["errors"]:
                scores.setdefault(e.get("claim"), {"errors": []})["errors"].append(e["check"])
            for row in verifier.verify(output, package, statements):
                scores.setdefault(row["claim"], {}).update(
                    entailment=row["entailment"], supported=row["supported"])
        for i, c in enumerate(output["claims"], start=1):
            s = scores.get(i, {})
            rows.append({
                "image_id": image_id, "system": v, "claim": i, "kind": c["kind"],
                "text": c["text"],
                "case_fields": ";".join(c.get("case_fields", [])),
                "evidence_ids": ";".join(c.get("evidence_ids", [])),
                "check_errors": ";".join(s.get("errors", [])),
                "entailment": s.get("entailment"),
                "supported_nli": s.get("supported"),
            })
    claims = pd.DataFrame(rows)
    if claims.empty:
        print("No results yet.")
        return
    claims.to_csv(out / "claims.csv", index=False)

    rng = random.Random(0)
    uids = list(range(len(claims)))
    rng.shuffle(uids)
    claims["uid"] = [f"C{u:05d}" for u in uids]
    sheet = claims.sample(frac=1, random_state=0)[["uid", "image_id", "text"]]
    sheet = sheet.assign(support="", image_claim="", misleading="", note="")  # docs/annotation_guidelines.md
    sheet.to_csv(out / "annotation_sheet.csv", index=False)
    claims[["uid", "image_id", "system", "claim"]].to_csv(
        out / "annotation_key.csv", index=False)

    if len(claims):
        claims["supported_nli"] = claims["supported_nli"].map({True: 1.0, False: 0.0})
        summary = claims.groupby("system").agg(
            cases=("image_id", "nunique"), claims=("text", "size"),
            nli_supported=("supported_nli", "mean"))
        print("\n" + summary.round(3).to_string())
        b4 = [r["agent"] for (_, v), r in done.items() if v == "b4"]
        if b4:
            repaired = sum(a["rounds"] for a in b4)
            removed = sum(len(a["removed"]) for a in b4)
            print(f"\nB4: {len(b4)} cases, {repaired} repaired, {removed} claims removed")
    print(f"\nWrote {out.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
