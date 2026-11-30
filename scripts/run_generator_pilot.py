"""Pilot of the explanation generator on development cases (Stage 4).

Selects a small, fixed sample of out-of-fold development images in five
strata, builds each case package with the fold models that never saw the
image, generates an explanation, and runs the deterministic checks. The true
diagnosis is used only to select and report cases; it is never sent to the LLM.

Strata (seeded, PER_STRATUM each):
  missed_mel     true melanoma, decision not melanoma
  unanimous_nv   all five vote nevus, decision nevus, correct, not referred
  uncertain      R3 fired (confidence below T_CONF)
  escalation     R2 fired (a member votes melanoma, decision not melanoma)
  malignant_ok   correct malignant decision (R1)

No test image is used. The pilot is for debugging the prompt and the checks;
its outputs are not Stage 5 results.

Run:
    python -m scripts.run_generator_pilot --dry-run   # packages and requests only
    python -m scripts.run_generator_pilot --device mps
"""

import argparse
import json

import numpy as np
import pandas as pd
from PIL import Image

from scripts.freeze_agent_rules import decide, rules
from src import config
from src.agent.case_package import AGENT_CONFIG, CaseBuilder
from src.agent.checks import check
from src.agent.explainer import GENERATOR, Generator
from src.data.datasets import build_image_index
from src.data.training_utils import CLASSES
from src.explainability.gradcam import FROZEN_ENSEMBLE
from src.explainability.gradcam_oof import fold_parameters, oof_tables
from src.explainability.metadata_oof import oof_ensemble_probs

OUT = config.ROOT / "experiments" / "agent" / "pilot"
PER_STRATUM = 4
SEED = 0
IDX = {c: i for i, c in enumerate(CLASSES)}


def select_cases() -> pd.DataFrame:
    frozen = json.loads(FROZEN_ENSEMBLE.read_text())["ensemble"]
    agent = json.loads(AGENT_CONFIG.read_text())
    members = list(frozen["members"])
    weights = np.asarray(frozen["weights"], dtype=np.float64)
    tables = oof_tables(members)
    member_t, ens_t = fold_parameters(members, tables, weights)
    ref = tables[members[0]]
    folds = ref["fold"].to_numpy()
    y = ref["true"].map(IDX).to_numpy()
    probs, _, votes = oof_ensemble_probs(tables, members, weights, member_t, ens_t, folds)
    pred = decide(probs, agent["decision"]["mel_threshold"])
    r = agent["referral_rules"]
    fired = rules(pred, probs, votes, r["R3_uncertain"]["t_conf"], r["R4_nevus"]["t_nv"])
    referred = np.any(np.stack(list(fired.values())), axis=0)
    correct = pred == y
    strata = {
        "missed_mel": (y == IDX["mel"]) & (pred != IDX["mel"]),
        "unanimous_nv": (votes == IDX["nv"]).all(axis=1)
        & (pred == IDX["nv"]) & correct & ~referred,
        "uncertain": fired["R3_uncertain"],
        "escalation": fired["R2_escalation"],
        "malignant_ok": fired["R1_malignant"] & correct,
    }
    rng = np.random.default_rng(SEED)
    taken, rows = set(), []
    for name, mask in strata.items():
        pool = [i for i in np.flatnonzero(mask) if i not in taken]
        for i in rng.choice(pool, size=min(PER_STRATUM, len(pool)), replace=False):
            taken.add(int(i))
            rows.append(
                {
                    "image_id": ref.index[i],
                    "stratum": name,
                    "fold": int(folds[i]),
                    "true": CLASSES[y[i]],
                    "decision_oof": CLASSES[pred[i]],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explanation generator pilot.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", default=GENERATOR["model"])
    args = parser.parse_args()

    cases = select_cases()
    print(cases.groupby("stratum").size().to_string(), "\n")
    (OUT / "packages").mkdir(parents=True, exist_ok=True)
    index = build_image_index()
    generator = Generator({"model": args.model}, log_path=OUT / "generator_log.jsonl")
    statements = generator.statements
    prompt = generator.settings["prompt"]
    log = OUT / "generator_log.jsonl"
    done = set()
    if log.exists() and not args.dry_run:
        for line in log.read_text().splitlines():
            r = json.loads(line)
            served = r.get("model_returned") or r["model_requested"]
            if r.get("output") and r["prompt"] == prompt and served.startswith(args.model):
                done.add(r["image_id"])
    cases = cases[~cases["image_id"].isin(done)]
    print(f"Already generated with {prompt}: {len(done)} | to do: {len(cases)}")
    rows, stop = [], False
    for fold, group in cases.groupby("fold"):
        if stop:
            break
        builder = CaseBuilder(fold=int(fold), device=args.device)
        for case in group.itertuples():
            with Image.open(index[case.image_id]) as im:
                package, _ = builder.build(im.convert("RGB"), image_id=case.image_id)
            (OUT / "packages" / f"{case.image_id}.json").write_text(
                json.dumps(package, indent=1)
            )
            row = {**case._asdict(), "decision": package["decision"]["class"],
                   "refer": package["referral"]["refer"]}
            row.pop("Index")
            if args.dry_run:
                request = json.dumps(generator.request(package))
                row["request_chars"] = len(request)
                print(f"{case.image_id} {case.stratum:13s} request {len(request)} chars")
                rows.append(row)
                continue
            record = generator.generate(package, source="pilot")
            result = (
                check(record["output"], package, statements)
                if record["output"] else None
            )
            row.update(
                error=record.get("error"),
                claims=len(record["output"]["claims"]) if record["output"] else None,
                passed=result["passed"] if result else False,
                errors=json.dumps(result["errors"]) if result else None,
                warnings=json.dumps(result["warnings"]) if result else None,
                tokens_in=(record.get("tokens") or {}).get("input"),
                tokens_out=(record.get("tokens") or {}).get("output"),
                tokens_thinking=(record.get("tokens") or {}).get("thinking"),
                latency_s=record.get("latency_s"),
                model_returned=record.get("model_returned"),
            )
            status = "ERROR " + record["error"] if record.get("error") else (
                f"passed={row['passed']} claims={row['claims']} "
                f"warnings={len(result['warnings'])}"
            )
            if record.get("model_mismatch"):
                status += f" | WARNING served by {record['model_returned']}"
            print(f"{case.image_id} {case.stratum:13s} {status[:200]}")
            rows.append(row)
            if "PerDay" in (record.get("error") or ""):
                print("\nDaily quota reached: stopping. Rerun later; done cases are skipped.")
                stop = True
                break
        del builder

    name = "dry_run.csv" if args.dry_run else f"pilot_results_{prompt}.csv"
    table = pd.DataFrame(rows)
    if not args.dry_run and (OUT / name).exists():  # keep rows of earlier partial runs
        old = pd.read_csv(OUT / name)
        old = old[old["error"].isna() & ~old["image_id"].isin(table.get("image_id", []))]
        table = pd.concat([old, table], ignore_index=True)
    table.to_csv(OUT / name, index=False)
    if not args.dry_run:
        ok = table["error"].isna()
        print(f"\nValid outputs: {ok.sum()}/{len(table)}")
        print(f"Passed deterministic checks: {table['passed'].sum()}/{len(table)}")
        print(f"Mean tokens in/out/thinking: {table['tokens_in'].mean():.0f} / "
              f"{table['tokens_out'].mean():.0f} / {table['tokens_thinking'].mean():.0f}")
        print(f"Mean latency: {table['latency_s'].mean():.1f} s")
    print(f"Wrote {(OUT / name).relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
