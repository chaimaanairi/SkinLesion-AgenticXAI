"""Source review and freeze of the evidence base (before Stage 5).

1. Review: shows every statement with its source (citation and link) and asks
   whether the statement is faithful to the source. Answers are saved after each
   statement in evidence/evidence_review.csv; q stops, rerunning continues.
2. Freeze: when every statement is confirmed, the validator is run, the file is
   marked version 1.0 / frozen, and its SHA-256 is written to
   evidence/evidence_freeze.json. A statement marked "n" blocks the freeze until
   it is corrected in the YAML (then rerun; its review is reset).

The review is by the author against the cited sources; no clinical expert
review is claimed.

Run:
    python -m scripts.freeze_evidence
"""

import hashlib
import json
import re
import subprocess
import sys
import textwrap
from datetime import date

import pandas as pd
import yaml

from src import config

PATH = config.ROOT / "evidence" / "evidence_base.yaml"
REVIEW = config.ROOT / "evidence" / "evidence_review.csv"
FREEZE = config.ROOT / "evidence" / "evidence_freeze.json"
VERSION = "1.0"


def text_sha(text: str) -> str:
    return hashlib.sha256(text.strip().encode()).hexdigest()[:12]


def review(data) -> pd.DataFrame:
    sources = data["sources"]
    old = pd.read_csv(REVIEW, dtype=str, keep_default_na=False) if REVIEW.exists() else None
    rows = []
    for s in data["statements"]:
        row = {"id": s["id"], "source": s["source"], "text_sha": text_sha(s["text"]),
               "faithful": "", "note": ""}
        if old is not None:
            prev = old[(old["id"] == s["id"]) & (old["text_sha"] == row["text_sha"])]
            if len(prev):  # same statement text: keep the earlier answer
                row["faithful"], row["note"] = prev.iloc[0]["faithful"], prev.iloc[0]["note"]
        rows.append(row)
    table = pd.DataFrame(rows)
    todo = [i for i in table.index if table.at[i, "faithful"] == ""]
    by_id = {s["id"]: s for s in data["statements"]}
    print(f"Statements: {len(table)} | still to review: {len(todo)}")
    for n, i in enumerate(todo, 1):
        s = by_id[table.at[i, "id"]]
        src = sources[s["source"]]
        print("\n" + "=" * 90)
        print(f"{s['id']}  ({n} of {len(todo)})   type: {s['type']}")
        print(textwrap.fill(s["text"].strip(), 88, initial_indent="  ", subsequent_indent="  "))
        print(f"\n  Source: {src['citation']}")
        print(f"  Link:   {src['url']}")
        if s.get("location"):
            print(f"  Where:  {s['location']}")
        a = ""
        while a not in ("y", "n", "q"):
            a = input("\nDoes the source say this? y / n (q quit): ").strip().lower()
        if a == "q":
            break
        table.at[i, "faithful"] = a
        if a == "n":
            table.at[i, "note"] = input("What is wrong? ").strip()
        table.to_csv(REVIEW, index=False)
    table.to_csv(REVIEW, index=False)
    return table


def freeze(raw: str) -> None:
    out = re.sub(r'^version:.*$', f'version: "{VERSION}"', raw, count=1, flags=re.M)
    out = re.sub(r'^frozen:.*$', "frozen: true", out, count=1, flags=re.M)
    note = (f"# STATUS: FROZEN {VERSION} ({date.today().isoformat()}). Every statement was\n"
            "# checked against its cited source by the author (evidence/evidence_review.csv);\n"
            "# no clinical expert review is claimed. After freezing, no statement is\n"
            "# changed on the basis of agent results.\n")
    out, n = re.subn(r"^# STATUS:.*?agent results\.\n", note, out, count=1, flags=re.M | re.S)
    if n == 0:
        out = note + out
    PATH.write_text(out)
    check = subprocess.run([sys.executable, "-m", "scripts.validate_evidence"],
                           cwd=config.ROOT, capture_output=True, text=True)
    print(check.stdout)
    if check.returncode != 0:
        PATH.write_text(raw)
        sys.exit("Validator failed: freeze undone.")
    info = {"version": VERSION, "date": date.today().isoformat(),
            "sha256": hashlib.sha256(out.encode()).hexdigest(),
            "statements": len(yaml.safe_load(out)["statements"]),
            "review": "author, against cited sources; no clinical expert review"}
    FREEZE.write_text(json.dumps(info, indent=2))
    print(f"FROZEN {VERSION} | sha256 {info['sha256'][:12]}")


def main() -> None:
    raw = PATH.read_text()
    data = yaml.safe_load(raw)
    if data.get("frozen") is True:
        sys.exit(f"Already frozen (version {data['version']}). Nothing to do.")
    table = review(data)
    pending = (table["faithful"] == "").sum()
    wrong = table[table["faithful"] == "n"]
    if pending:
        print(f"\n{pending} statements not reviewed yet. Rerun to continue.")
    elif len(wrong):
        print("\nNot frozen. Correct these statements in the YAML, then rerun:")
        for r in wrong.itertuples():
            print(f"  {r.id}: {r.note}")
    else:
        freeze(raw)


if __name__ == "__main__":
    main()
