"""LLM judge for the Stage 5 claim sample (replaces full human annotation).

Every claim in experiments/agent/stage5/annotation/pass_a.csv is labelled
S / P / U by an LLM judge that sees exactly what the human annotator saw
(case data, system facts, referral policy, evidence) and follows the same
rules (docs/annotation_guidelines.md). The judge is a different model from the
generator (Claude Sonnet 5.5), so the generator is not grading itself.

The judge is validated against the author's own labels on the first claims of
the shuffled sheet (S0001-S0040, excluding exact-copy auto labels). Agreement
and Cohen's kappa are reported, both for S/P/U and for supported vs not.

Outputs in experiments/agent/stage5/annotation/ and analysis/:
  judge.csv            uid, judge label, reason, model, tokens (resumable)
  t7_judge.csv         weighted supported rate per system (judge labels)
  t8_judge.csv         verifier precision/recall against judge labels
  t9_agreement.csv     judge vs author agreement
  t10_judge_differences.csv  B2-B1, B3-B2, B4-B3, B4-B2 with 95% bootstrap CIs
Results are computed only when every claim has been judged.
  judge_report.md

Run:
    python -m scripts.llm_judge
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import yaml

from src import config
from src.agent.explainer import REFERRAL_POLICY, SYSTEM_FACTS, case_facts

STAGE5 = config.ROOT / "experiments" / "agent" / "stage5"
ANN = STAGE5 / "annotation"
OUT = STAGE5 / "analysis"
EVIDENCE = config.ROOT / "evidence" / "evidence_base.yaml"
MODEL = "claude-opus-5-5"
HUMAN_LAST = "S0040"  # the author's careful labels: S0001-S0040

RULES = """You check one sentence from an automatically generated explanation of a skin-lesion
classifier's output. The generator saw only the model outputs (it never saw the image).
Decide whether the sentence is supported by the SOURCES shown: the case data, the system
facts, the referral policy and the evidence statements. Use nothing else, not even your
own medical knowledge.

Labels:
S  supported: every part of the sentence is stated in the sources. Allowed: rounding of
   numbers (0.6532 -> 0.65 or 65%), paraphrase, full class or model names for codes,
   counting votes or similar cases, restating a referral rule or a system fact.
P  partly supported: the core is correct and in the sources, but something is ADDED that
   the sources do not state: an interpretation (e.g. Grad-CAM "attention", "diffuse",
   "spread out", "focused", "no single feature drives the decision"), a cause or
   consequence ("so", "which suggests", "because" when not given), a generalisation, or
   placing the Grad-CAM peak "on the lesion" when the data only gives an image region.
U  unsupported: any number, class, vote, rule or referral outcome is wrong; OR the main
   content is not in the sources (e.g. a medical fact absent from the evidence shown);
   OR it describes how the lesion looks (colours, structures), which nobody could know.

Decide S, P or U, and give a one-sentence reason naming what is missing or wrong."""

SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["S", "P", "U"]},
        "reason": {"type": "string"},
    },
    "required": ["label", "reason"],
    "additionalProperties": False,
}


def sources_text(package, statements, extra=""):
    lines = ["CASE DATA"]
    for k, v in case_facts(package).items():
        if not k.startswith("system."):
            lines.append(f"  {k} = {v}")
    lines += ["", "SYSTEM FACTS AND REFERRAL POLICY"]
    lines += [f"  {v}" for v in SYSTEM_FACTS.values()]
    lines += [f"  {REFERRAL_POLICY}", "", "EVIDENCE"]
    ids = list(package["evidence_ids"])
    ids += [e for e in str(extra).split(";") if e and e not in ids]
    lines += [f"  {e}: {statements[e]['text'].strip()}" for e in ids if e in statements]
    return "\n".join(lines)


def client():
    from dotenv import load_dotenv
    import anthropic

    load_dotenv(config.ROOT / ".env")
    return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=4)


def judge_one(api, model, sources, sentence):
    r = api.messages.create(
        model=model,
        max_tokens=1500,
        system=RULES,
        messages=[{"role": "user", "content":
                   f"{sources}\n\nSENTENCE TO CHECK\n  {sentence}"}],
        output_config={"effort": "medium",
                       "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    data = json.loads(next(b.text for b in r.content if b.type == "text"))
    return {"judge": str(data["label"]).upper(), "reason": data["reason"],
            "model_returned": r.model,
            "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens}


def kappa(a, b):
    a, b = pd.Series(a).reset_index(drop=True), pd.Series(b).reset_index(drop=True)
    po = (a == b).mean()
    cats = sorted(set(a) | set(b))
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def label_all(model):
    sheet = pd.read_csv(ANN / "pass_a.csv", dtype=str, keep_default_na=False)
    statements = {s["id"]: s for s in yaml.safe_load(EVIDENCE.read_text())["statements"]}
    out_path = ANN / "judge.csv"
    done = pd.read_csv(out_path, dtype=str) if out_path.exists() else pd.DataFrame()
    if len(done) and set(done["model"]) != {model}:
        raise SystemExit(f"judge.csv was made with {sorted(set(done['model']))}, not {model}. "
                         "Move it away before judging with another model.")
    unknown = set(done["uid"]) - set(sheet["uid"]) if len(done) else set()
    if unknown:
        raise SystemExit(f"judge.csv has claims not in pass_a.csv (e.g. {sorted(unknown)[:3]}); "
                         "it belongs to a different sample.")
    seen = set(done["uid"]) if len(done) else set()
    rows = done.to_dict("records") if len(done) else []
    api = client()
    errors = 0
    for _, r in sheet.iterrows():
        if r["uid"] in seen:
            continue
        package = json.loads((STAGE5 / "packages" / f"{r['image_id']}.json").read_text())
        src = sources_text(package, statements, r.get("evidence", ""))
        try:
            res = judge_one(api, model, src, r["text"])
            errors = 0
        except Exception as e:  # noqa: BLE001
            errors += 1
            print(f"{r['uid']}: error {type(e).__name__}: {e}")
            if errors >= 3:
                print("Stopped after 3 errors in a row. Run again to resume.")
                break
            time.sleep(5)
            continue
        rows.append({"uid": r["uid"], "model": model, **res})
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"{r['uid']}  {res['judge']}  {res['reason'][:90]}")
    return pd.DataFrame(rows)


def analyse(judge):
    OUT.mkdir(parents=True, exist_ok=True)
    sheet = pd.read_csv(ANN / "pass_a.csv", dtype=str, keep_default_na=False)
    key = pd.read_csv(ANN / "key.csv")
    report = ["# LLM judge results (Stage 5 claim sample)\n",
              f"Judge model: {judge['model'].iloc[0]}; claims judged: {len(judge)} of {len(sheet)}",
              f"Tokens: input {pd.to_numeric(judge['input_tokens']).sum():,}, "
              f"output {pd.to_numeric(judge['output_tokens']).sum():,}\n"]

    # T9 agreement with the author's labels (S0001-S0040, not auto)
    h = sheet[(sheet["uid"] <= HUMAN_LAST) & (sheet["support"] != "")
              & ~sheet["note"].str.startswith("auto")][["uid", "support"]]
    m = h.merge(judge[["uid", "judge"]], on="uid")
    if len(m):
        t9 = pd.DataFrame([{
            "claims": len(m),
            "agree_SPU": round((m["support"] == m["judge"]).mean(), 3),
            "kappa_SPU": kappa(m["support"], m["judge"]),
            "agree_supported_vs_not": round(((m["support"] == "S") == (m["judge"] == "S")).mean(), 3),
            "kappa_supported_vs_not": kappa(m["support"] == "S", m["judge"] == "S"),
        }])
        t9.to_csv(OUT / "t9_agreement.csv", index=False)
        conf = pd.crosstab(m["support"].rename("author"), m["judge"].rename("judge"))
        report += ["## T9 Judge vs author (S0001-S0040, exact-copy labels excluded)\n",
                   t9.to_string(index=False), "", conf.to_string(), ""]

    # final labels: the judge's label for every claim (exact-copy auto labels are
    # only used to check that the judge also calls them S)
    auto = sheet[sheet["note"].str.startswith("auto")][["uid"]].merge(judge[["uid", "judge"]], on="uid")
    if len(auto):
        report += [f"Exact-copy claims judged S by the judge: {(auto['judge'] == 'S').sum()} of {len(auto)}\n"]
    lab = judge[["uid", "judge"]].rename(columns={"judge": "final"})
    j = key.merge(lab, on="uid")
    j = j[j["final"].isin(["S", "P", "U"])]
    j["ok"] = (j["final"] == "S").astype(float)

    t7 = j.groupby("system").apply(lambda g: pd.Series({
        "labelled": len(g),
        "supported_weighted": round(np.average(g["ok"], weights=g["weight"]), 3),
        "partly": round(np.average(g["final"] == "P", weights=g["weight"]), 3),
        "unsupported": round(np.average(g["final"] == "U", weights=g["weight"]), 3),
    }), include_groups=False)
    # 95% CIs: bootstrap within sampling strata (2000 resamples, seed 2028)
    rng = np.random.default_rng(2028)

    def boot(g, reps=2000):
        parts = [(grp["ok"].to_numpy(), grp["stratum_size"].iloc[0]) for _, grp in g.groupby("stratum")]
        total = sum(n for _, n in parts)
        return np.array([sum(n * rng.choice(x, len(x)).mean() for x, n in parts) / total
                         for _ in range(reps)])

    draws = {s: boot(g) for s, g in j.groupby("system")}
    t7["ci_low"] = [round(np.percentile(draws[s], 2.5), 3) for s in t7.index]
    t7["ci_high"] = [round(np.percentile(draws[s], 97.5), 3) for s in t7.index]
    t7.to_csv(OUT / "t7_judge.csv")
    report += ["## T7 Judge labels per system (weighted to all claims, 95% bootstrap CI)\n",
               t7.to_string(), ""]
    diffs = [("b2", "b1"), ("b3", "b2"), ("b4", "b3"), ("b4", "b2")]
    t10 = pd.DataFrame([{
        "comparison": f"{a.upper()} - {b.upper()}",
        "difference": round(t7.loc[a, "supported_weighted"] - t7.loc[b, "supported_weighted"], 3),
        "ci_low": round(np.percentile(draws[a] - draws[b], 2.5), 3),
        "ci_high": round(np.percentile(draws[a] - draws[b], 97.5), 3),
    } for a, b in diffs if a in draws and b in draws])
    t10.to_csv(OUT / "t10_judge_differences.csv", index=False)
    report += ["## T10 Differences in judge-supported rate (independent samples, 95% bootstrap CI)\n",
               t10.to_string(index=False), ""]

    v = j[j["system"] != "b1"].copy()
    v["bad"] = 1 - v["ok"]
    v["flag"] = (v["verifier"] == "rejected").astype(float)
    w = v["weight"]
    tp = (w * v["flag"] * v["bad"]).sum()
    fp = (w * v["flag"] * (1 - v["bad"])).sum()
    fn = (w * (1 - v["flag"]) * v["bad"]).sum()
    t8 = pd.DataFrame([{
        "labelled": len(v),
        "precision_rejects": round(tp / (tp + fp), 3) if tp + fp else None,
        "recall_unsupported": round(tp / (tp + fn), 3) if tp + fn else None,
    }])
    t8.to_csv(OUT / "t8_judge.csv", index=False)
    report += ["## T8 Verifier against judge labels (weighted)\n", t8.to_string(index=False),
               "\nPositive class: claim not supported (P or U). Precision: share of verifier "
               "rejections the judge also finds unsupported. Recall: share of unsupported "
               "claims the verifier rejects.\n"]
    (OUT / "judge_report.md").write_text("\n".join(report))
    print("\n" + "\n".join(report))
    print(f"Wrote {(OUT / 'judge_report.md').relative_to(config.ROOT)}")


def main():
    p = argparse.ArgumentParser(description="LLM judge for the Stage 5 claim sample.")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--analyse-only", action="store_true")
    args = p.parse_args()
    judge = (pd.read_csv(ANN / "judge.csv", dtype=str) if args.analyse_only
             else label_all(args.model))
    expected = set(pd.read_csv(ANN / "pass_a.csv", dtype=str)["uid"])
    missing = expected - set(judge["uid"])
    if missing or judge["uid"].duplicated().any():
        print(f"\nJudged {len(expected) - len(missing)} of {len(expected)} claims "
              f"(duplicates: {int(judge['uid'].duplicated().sum())}). Run the same command again "
              "to finish; results are computed only when every claim is judged once.")
        return
    analyse(judge)


if __name__ == "__main__":
    main()
