"""Structural check of the evidence base (run before every commit of it).

Checks: required fields, unique IDs, ID prefix matches the diagnosis, every
statement cites a listed source, every source is used, allowed types and
diagnoses. It does NOT check whether a statement is true to its source; that is
the manual claim-by-claim audit before freezing.

Run:
    python -m scripts.validate_evidence
"""

import collections
import sys
from pathlib import Path

import yaml

PATH = Path(__file__).resolve().parents[1] / "evidence" / "evidence_base.yaml"
TYPES = {"definition", "criterion", "differential", "dataset", "limitation"}
PREFIX = {
    "all": "GEN", "mel": "MEL", "nv": "NV", "bkl": "BKL",
    "akiec": "AKIEC", "bcc": "BCC", "df": "DF", "vasc": "VASC",
}  # fmt: skip


def main() -> None:
    data = yaml.safe_load(PATH.read_text())
    sources, statements = data["sources"], data["statements"]
    errors = []
    ids = [s.get("id") for s in statements]
    for dup, n in collections.Counter(ids).items():
        if n > 1:
            errors.append(f"duplicate id {dup}")
    for s in statements:
        sid = s.get("id", "?")
        for field in ("id", "diagnosis", "type", "text", "source"):
            if not s.get(field):
                errors.append(f"{sid}: missing {field}")
        if s.get("diagnosis") not in PREFIX:
            errors.append(f"{sid}: unknown diagnosis {s.get('diagnosis')}")
        elif not sid.startswith(PREFIX[s["diagnosis"]] + "-"):
            errors.append(f"{sid}: prefix does not match diagnosis {s['diagnosis']}")
        if s.get("type") not in TYPES:
            errors.append(f"{sid}: unknown type {s.get('type')}")
        if s.get("source") not in sources:
            errors.append(f"{sid}: source {s.get('source')} not listed")
    unused = set(sources) - {s.get("source") for s in statements}
    errors += [f"source {u} is never cited" for u in sorted(unused)]
    for key, src in sources.items():
        if not src.get("citation") or not src.get("url"):
            errors.append(f"source {key}: citation or url missing")

    counts = collections.Counter(s["diagnosis"] for s in statements)
    print(f"Evidence base {data['version']} (frozen: {data['frozen']})")
    print(f"{len(statements)} statements, {len(sources)} sources")
    print("per diagnosis: " + ", ".join(f"{k} {counts[k]}" for k in PREFIX))
    if errors:
        print("\n".join(["FAILED:"] + errors))
        sys.exit(1)
    print("VALID")


if __name__ == "__main__":
    main()
