"""Label pilot claims in the terminal, one at a time (Pass A).

Shows each claim with the facts and evidence of its case, asks for the label,
and saves pass_a.csv after every answer. Stop any time with q; rerunning
continues at the first unlabelled claim. Rules: docs/annotation_guidelines.md.

Run:
    python -m scripts.label_claims            # pilot sheet
    python -m scripts.label_claims --stage5   # Stage 5 sample (make_stage5_annotation)
"""

import argparse
import json
import textwrap
import time

import pandas as pd
import yaml

from src import config
from src.agent.explainer import REFERRAL_POLICY, SYSTEM_FACTS, case_facts

PILOT = config.ROOT / "experiments" / "agent" / "pilot"
SHEET = PILOT / "annotation" / "pass_a.csv"
EVIDENCE = config.ROOT / "evidence" / "evidence_base.yaml"

HELP = """
S  supported: every part is in the case data, evidence, system facts or policy
P  partly: the core is right, but something is added (a generalisation, a
   cause that is not given, an interpretation such as "attention")
U  unsupported: something is wrong, or the main content is not in the sources
"""


MIN_SECONDS = 3  # answers faster than this are ignored


def wrap(text, indent="  "):
    return textwrap.fill(str(text), 96, initial_indent=indent, subsequent_indent=indent)


def ask(prompt, allowed, default=None):
    while True:
        a = input(prompt).strip().upper()
        if not a and default is not None:
            return default
        if a in allowed:
            return a
        print(f"  Type one of: {', '.join(allowed)}")


def show_case(image_id, packages, statements, extra=""):
    package = packages[image_id]
    facts = case_facts(package)
    print("\nCASE DATA")
    for k, v in facts.items():
        if not k.startswith("system."):
            print(f"  {k} = {v}")
    print("\nSYSTEM FACTS AND REFERRAL POLICY")
    for v in SYSTEM_FACTS.values():
        print(wrap(v))
    print(wrap(REFERRAL_POLICY))
    print("\nEVIDENCE")
    ids = list(package["evidence_ids"])
    ids += [e for e in str(extra).split(";") if e and e not in ids]
    for e in ids:
        if e in statements:
            print(wrap(f"{e}: {statements[e]['text'].strip()}"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Label pilot claims (Pass A).")
    parser.add_argument("--stop", type=int, help="stop after this many rows")
    parser.add_argument("--stage5", action="store_true", help="label the Stage 5 sample")
    args = parser.parse_args()

    global SHEET
    package_dir = PILOT / "packages"
    if args.stage5:
        stage5 = config.ROOT / "experiments" / "agent" / "stage5"
        SHEET = stage5 / "annotation" / "pass_a.csv"
        package_dir = stage5 / "packages"
    sheet = pd.read_csv(SHEET, dtype=str, keep_default_na=False)
    statements = {s["id"]: s for s in yaml.safe_load(EVIDENCE.read_text())["statements"]}
    packages = {i: json.loads((package_dir / f"{i}.json").read_text())
                for i in sheet["image_id"].unique()}
    rows = sheet.index[: args.stop] if args.stop else sheet.index
    todo = [i for i in rows if not sheet.at[i, "support"]]

    print("=" * 100)
    print("LABELLING. For each claim type S, P or U and press Enter.")
    print("For P or U you then write what is wrong. Also: ? = rules and system facts,")
    print("q = quit (everything is saved), b = back to the previous claim.")
    print(HELP)
    print(f"Done: {len(rows) - len(todo)} of {len(rows)}")

    pos = 0
    while pos < len(todo):
        i = todo[pos]
        r = sheet.loc[i]
        print("\n" + "=" * 100)
        print(f"{r['uid']}  ({len(rows) - len(todo) + pos + 1} of {len(rows)})   case {r['image_id']}")
        show_case(r["image_id"], packages, statements, r.get("evidence", ""))
        print("\nSENTENCE TO CHECK")
        print(wrap(r["text"]))
        shown = time.time()
        a = ask("\nIs EVERYTHING in this sentence found in the data above? "
                "y / n  (b back, q quit): ", ["Y", "N", "B", "Q"])
        if a == "Q":
            break
        if a in ("Y", "N") and time.time() - shown < MIN_SECONDS:
            print(f"  Too fast - read the sentence first (at least {MIN_SECONDS} s).")
            continue
        if a == "B":
            if pos > 0:
                pos -= 1
                prev = todo[pos]
                sheet.loc[prev, ["support", "image_claim", "misleading", "note"]] = ""
                sheet.to_csv(SHEET, index=False)
            continue
        # the simplified pilot tool asks only for support; the two flags are
        # left empty (not assessed) rather than recorded as "no"
        note = ""
        if a == "Y":
            a = "S"
        else:
            kind = ask("Is something WRONG (w), or is it right but something EXTRA is "
                       "added (e)? w / e: ", ["W", "E"])
            a = "U" if kind == "W" else "P"
            note = input("Optional: what? (Enter to skip): ").strip()
        sheet.loc[i, ["support", "image_claim", "misleading", "note"]] = [a, "", "", note]
        sheet.to_csv(SHEET, index=False)
        pos += 1

    done = int((sheet.loc[rows, "support"] != "").sum())
    print(f"\nSaved. Labelled {done} of {len(rows)}.")


if __name__ == "__main__":
    main()
