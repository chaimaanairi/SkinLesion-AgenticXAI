"""Pre-fill Stage 5 labels that need no judgement: exact copies.

A claim is labelled S automatically only if its text, after lower-casing and
removing punctuation, appears word for word inside one of the sources shown to
the annotator for that claim: a system fact, the referral policy or an evidence
statement. Everything else is left for the human annotator. Auto-labelled rows
get the note "auto: exact copy of <source>". Rows already labelled P or U that
are exact copies are corrected to S, so the rule is applied to every row alike.
"""

import json
import re

import pandas as pd
import yaml

from src import config
from src.agent.explainer import REFERRAL_POLICY, SYSTEM_FACTS

STAGE5 = config.ROOT / "experiments" / "agent" / "stage5"
SHEET = STAGE5 / "annotation" / "pass_a.csv"
EVIDENCE = config.ROOT / "evidence" / "evidence_base.yaml"


def norm(text):
    text = str(text).lower().replace("\u2019", "'")
    text = re.sub(r"[^a-z0-9%'/ .-]+", " ", text)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    sheet = pd.read_csv(SHEET, dtype=str, keep_default_na=False)
    statements = {s["id"]: s["text"].strip()
                  for s in yaml.safe_load(EVIDENCE.read_text())["statements"]}
    fixed = {**SYSTEM_FACTS, "policy": REFERRAL_POLICY}
    filled, corrected = [], []
    for i, r in sheet.iterrows():
        package = json.loads((STAGE5 / "packages" / f"{r['image_id']}.json").read_text())
        ids = list(package["evidence_ids"])
        ids += [e for e in str(r.get("evidence", "")).split(";") if e and e not in ids]
        sources = dict(fixed)
        sources.update({e: statements[e] for e in ids if e in statements})
        claim = norm(r["text"])
        hit = next((n for n, s in sources.items() if len(claim) > 20 and claim in norm(s)), None)
        if not hit:
            continue
        if r["support"] == "":
            filled.append(r["uid"])
        elif r["support"] != "S":
            corrected.append(f"{r['uid']} ({r['support']} -> S)")
        else:
            continue
        sheet.loc[i, ["support", "image_claim", "misleading", "note"]] = \
            ["S", "", "", f"auto: exact copy of {hit}"]
    sheet.to_csv(SHEET, index=False)
    print(f"Auto-labelled S (exact copies): {len(filled)}")
    if corrected:
        print("Corrected to S (exact copies): " + ", ".join(corrected))
    print(f"Left for you to label: {int((sheet['support'] == '').sum())} of {len(sheet)}")


if __name__ == "__main__":
    main()
