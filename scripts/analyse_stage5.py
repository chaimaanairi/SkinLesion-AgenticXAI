"""Stage 5 analysis: thesis tables from the frozen B1-B4 run.

Reads experiments/agent/comparison/stage5/ (results, claims, log, run config)
and experiments/agent/stage5/ (cases with true diagnosis, packages). Writes
CSV tables and a short report to experiments/agent/stage5/analysis/.

Automatic measures (all claims):
  T1  per system: explanations, claims, claims per explanation, deterministic
      check errors, verifier-supported rate (B2-B4), explanations with every
      claim supported, recommendation matching the referral policy
  T2  full agent (B4): cases repaired, claims removed, recommendation corrected
  T3  verifier-supported rate by diagnosis risk (malignant vs benign) and system
  T4  paired differences per case (B3-B2, B4-B3) in supported rate, with 95%
      bootstrap CIs over cases
  T5  cost, tokens and latency per system
  T6  decisions and referral on the 200 cases (context only: the cases were
      sampled by diagnosis, so these are not test-set performance figures)

Human labels (if experiments/agent/stage5/annotation/pass_a.csv is labelled):
  T7  weighted supported rate (S) per system, from the stratified sample
  T8  verifier against human labels (S = supported; P and U = not), weighted:
      precision and recall for detecting unsupported claims, B2-B4

Run:
    python -m scripts.analyse_stage5
"""

import json

import numpy as np
import pandas as pd

from src import config

RUN = config.ROOT / "experiments" / "agent" / "comparison" / "stage5"
STAGE5 = config.ROOT / "experiments" / "agent" / "stage5"
OUT = STAGE5 / "analysis"
MALIGNANT = {"mel", "bcc", "akiec"}
SYSTEMS = ["b1", "b2", "b3", "b4"]


def load_jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def bootstrap_ci(values, n=5000, seed=0):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return values.mean(), *np.percentile(means, [2.5, 97.5])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(STAGE5 / "cases.csv").set_index("image_id")
    results = {(r["image_id"], r["variant"]): r for r in load_jsonl(RUN / "results.jsonl")}
    claims = pd.read_csv(RUN / "claims.csv", dtype={"check_errors": str})
    claims["check_errors"] = claims["check_errors"].fillna("")
    claims["supported"] = claims["supported_nli"].map({True: 1.0, False: 0.0})
    claims["dx"] = claims["image_id"].map(cases["dx"])
    claims["risk"] = np.where(claims["dx"].isin(MALIGNANT), "malignant", "benign")
    packages = {i: json.loads((STAGE5 / "packages" / f"{i}.json").read_text())
                for i in cases.index}
    report = [f"# Stage 5 results\n\nRun configuration: {RUN / 'run_config.json'}\n"]

    # T1
    rows = []
    for s in SYSTEMS:
        c = claims[claims["system"] == s]
        res = [r for (i, v), r in results.items() if v == s]
        per_case = c.groupby("image_id")["supported"].min()
        rec_ok = [r["output"]["recommendation"] ==
                  ("refer" if packages[r["image_id"]]["referral"]["refer"] else "no_referral")
                  for r in res]
        rows.append({
            "system": s, "explanations": len(res), "claims": len(c),
            "claims_per_explanation": round(len(c) / max(len(res), 1), 2),
            "claims_with_check_error": int((c["check_errors"] != "").sum()) if s != "b1" else None,
            "verifier_supported_rate": round(c["supported"].mean(), 3) if s != "b1" else None,
            "explanations_all_supported": round((per_case == 1).mean(), 3) if s != "b1" else None,
            "recommendation_correct": round(float(np.mean(rec_ok)), 3) if rec_ok else None,
        })
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "t1_systems.csv", index=False)
    report += ["## T1 Systems (automatic measures)\n", t1.to_string(index=False), ""]

    # T2
    agents = [r["agent"] for (i, v), r in results.items() if v == "b4"]
    t2 = pd.DataFrame([{
        "cases": len(agents),
        "repaired": sum(a["rounds"] for a in agents),
        "claims_rejected_in_draft": sum(len(a["rejected_round0"]) for a in agents),
        "claims_removed_after_repair": sum(len(a["removed"]) for a in agents),
        "recommendation_corrected": sum(bool(a.get("recommendation_corrected")) for a in agents),
    }])
    t2.to_csv(OUT / "t2_full_agent.csv", index=False)
    report += ["## T2 Full agent (B4)\n", t2.to_string(index=False), ""]

    # T3
    t3 = (claims[claims["system"] != "b1"]
          .pivot_table(index="risk", columns="system", values="supported", aggfunc="mean")
          .round(3))
    t3.to_csv(OUT / "t3_by_risk.csv")
    report += ["## T3 Verifier-supported rate by diagnosis risk\n", t3.to_string(), ""]

    # T4
    per = claims[claims["system"] != "b1"].pivot_table(
        index="image_id", columns="system", values="supported", aggfunc="mean")
    rows = []
    for a, b in (("b3", "b2"), ("b4", "b3"), ("b4", "b2")):
        if a in per and b in per:
            m, lo, hi = bootstrap_ci(per[a] - per[b])
            rows.append({"difference": f"{a} - {b}", "mean": round(m, 3),
                         "ci_low": round(lo, 3), "ci_high": round(hi, 3), "cases": len(per)})
    t4 = pd.DataFrame(rows)
    t4.to_csv(OUT / "t4_paired.csv", index=False)
    report += ["## T4 Paired differences in supported rate (per case, 95% bootstrap CI)\n",
               t4.to_string(index=False),
               "\nB4 removes the claims the verifier still rejects after one repair, so its "
               "verifier-supported rate is high by construction; the LLM-judge labels (judge_report.md) "
               "measure whether its claims are actually supported.\n"]

    # T5
    log = pd.DataFrame(load_jsonl(RUN / "log.jsonl"))
    log = log[log["error"].isna()]
    log["system"] = log["variant"]
    log.loc[log["prompt"].str.contains("repair", na=False), "system"] = "b4 repair"
    tok = pd.json_normalize(log["tokens"]).set_index(log.index)
    log["tokens_in"], log["tokens_out"] = tok["input"], tok["output"]
    t5 = log.groupby("system").agg(
        calls=("cost_usd", "size"), cost_usd=("cost_usd", "sum"),
        tokens_in_mean=("tokens_in", "mean"), tokens_out_mean=("tokens_out", "mean"),
        latency_s_mean=("latency_s", "mean")).round(3)
    t5.loc["total"] = [t5["calls"].sum(), round(t5["cost_usd"].sum(), 3), None, None, None]
    t5.to_csv(OUT / "t5_cost.csv")
    report += ["## T5 Cost and latency\n", t5.to_string(), ""]

    # T6
    rows = []
    for i, p in packages.items():
        rows.append({"dx": cases.at[i, "dx"], "decision": p["decision"]["class"],
                     "refer": p["referral"]["refer"]})
    d = pd.DataFrame(rows)
    d["correct"] = d["dx"] == d["decision"]
    t6 = d.groupby("dx").agg(cases=("dx", "size"), correct=("correct", "mean"),
                             referred=("refer", "mean")).round(3)
    t6.to_csv(OUT / "t6_cases_context.csv")
    report += ["## T6 Decisions and referral on the 200 cases (context only)\n",
               t6.to_string(),
               "\nCases were sampled by diagnosis (melanoma and malignant classes "
               "over-represented); these are not test-set performance figures.\n"]

    # T7, T8 (human labels)
    sheet = STAGE5 / "annotation" / "pass_a.csv"
    if sheet.exists():
        lab = pd.read_csv(sheet, dtype=str, keep_default_na=False)
        key = pd.read_csv(STAGE5 / "annotation" / "key.csv")
        h = key.merge(lab[["uid", "support", "note"]], on="uid")
        h = h[(h["support"] != "") & ~h["note"].str.startswith("auto")]  # exact-copy auto labels are not human labels
        if len(h):
            h["human_ok"] = (h["support"] == "S").astype(float)
            t7 = h.groupby("system").apply(lambda g: pd.Series({
                "labelled": len(g),
                "supported_weighted": round(np.average(g["human_ok"], weights=g["weight"]), 3),
                "partly": round(np.average(g["support"] == "P", weights=g["weight"]), 3),
                "unsupported": round(np.average(g["support"] == "U", weights=g["weight"]), 3),
            }), include_groups=False)
            t7.to_csv(OUT / "t7_human.csv")
            report += ["## T7 Human labels per system (weighted to all claims)\n",
                       t7.to_string(), ""]
            v = h[h["system"] != "b1"].copy()
            v["bad"] = 1 - v["human_ok"]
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
            t8.to_csv(OUT / "t8_verifier.csv", index=False)
            report += ["## T8 Verifier against human labels (weighted)\n",
                       t8.to_string(index=False),
                       "\nPositive class: claim not supported (P or U). Precision: share of "
                       "verifier rejections that humans also judge unsupported. Recall: share "
                       "of unsupported claims the verifier rejects.\n"]

    (OUT / "report.md").write_text("\n".join(report))
    print("\n".join(report))
    print(f"Wrote {OUT.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
