"""Deterministic checks on a generated explanation (verifier, first layer).

These checks need no LLM. They test what can be tested mechanically:
  errors (the explanation must not pass):
    - no_citation           a claim cites nothing
    - unknown_case_field    a cited key is not in the case facts
    - unknown_evidence      a cited evidence ID is not in the evidence base
    - evidence_not_offered  a cited evidence ID was not offered for this case
    - wrong_recommendation  the recommendation contradicts referral.refer
  warnings (for review; may be false alarms):
    - number_not_in_source  a number in the claim is not found in its cited
                            facts or evidence texts
    - feature_assertion     a case claim names a dermoscopic structure, which
                            the system cannot observe

Whether each claim is actually supported by what it cites is the second layer
(independent judge), evaluated against human annotation in Stage 5.
"""

import re

from src.agent.explainer import case_facts

TOP10 = re.compile(r"top\s?10\s?%", re.IGNORECASE)  # the name of a measure
NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(\s?%)?")
FEATURES = re.compile(
    r"\b(pigment network|network|globule|dots?\b|streaks?|veil|blotch|"
    r"regression|vessels?|vascular pattern|milia|comedo|fingerprint|"
    r"gyri|sulci|leaf-like|spoke|ovoid nest|lacunae|scale|rosette|"
    r"pseudopod|asymmetr)",
    re.IGNORECASE,
)


def _numbers(text):
    return [(float(n), bool(pct)) for n, pct in NUMBER.findall(text)]


def _matches(value: float, is_pct: bool, pool: list[float]) -> bool:
    for v in pool:
        if is_pct and abs(value / 100 - v) <= 0.006:
            return True
        if abs(value - v) <= 0.006 or (v <= 1 and abs(value - 100 * v) <= 0.6):
            return True
    return False


def check(explanation: dict, package: dict, statements: dict,
          offered: list[str] | None = None) -> dict:
    """offered: evidence IDs given to the LLM (default: those selected for the
    case; baseline B2 is offered the whole evidence base)."""
    facts = case_facts(package)
    offered = set(package["evidence_ids"] if offered is None else offered)
    errors, warnings = [], []
    for i, c in enumerate(explanation["claims"], start=1):
        if not c["case_fields"] and not c["evidence_ids"]:
            errors.append({"claim": i, "check": "no_citation"})
        for key in c["case_fields"]:
            if key not in facts:
                errors.append({"claim": i, "check": "unknown_case_field", "item": key})
        for eid in c["evidence_ids"]:
            if eid not in statements:
                errors.append({"claim": i, "check": "unknown_evidence", "item": eid})
            elif eid not in offered:
                errors.append({"claim": i, "check": "evidence_not_offered", "item": eid})

        pool = []
        for k in c["case_fields"]:
            v = facts.get(k)
            if isinstance(v, bool) or v is None:
                continue
            if isinstance(v, int | float):
                pool.append(float(v))
            else:  # numbers inside cited text facts, e.g. a rule's reason
                pool += [n for n, _ in _numbers(str(v))]
        for eid in c["evidence_ids"]:
            if eid in statements:
                pool += [n for n, _ in _numbers(statements[eid]["text"])]
        for value, is_pct in _numbers(TOP10.sub("", c["text"])):
            if not _matches(value, is_pct, pool):
                warnings.append(
                    {"claim": i, "check": "number_not_in_source", "item": value}
                )
        if c["kind"] == "case":
            hit = FEATURES.search(c["text"])
            if hit:
                warnings.append(
                    {"claim": i, "check": "feature_assertion", "item": hit.group(0)}
                )

    expected = "refer" if package["referral"]["refer"] else "no_referral"
    if explanation["recommendation"] != expected:
        errors.append({"check": "wrong_recommendation", "item": expected})
    return {"passed": not errors, "errors": errors, "warnings": warnings}
