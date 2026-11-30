"""Full agent (B4): generate, verify, repair once, remove what still fails.

A claim is rejected if the deterministic checks report an error for it, or if
the NLI verifier does not find it entailed by its cited support. Warnings from
the deterministic checks are kept for review but do not reject a claim.
"""

from src.agent.checks import check


def rejected_claims(explanation, package, statements, verifier, offered=None):
    """Claims to reject, with reasons, plus the verifier rows."""
    result = check(explanation, package, statements, offered)
    reasons: dict[int, list[str]] = {}
    for e in result["errors"]:
        if "claim" in e:
            reasons.setdefault(e["claim"], []).append(
                f"{e['check']}" + (f": {e['item']}" if "item" in e else "")
            )
    rows = verifier.verify(explanation, package, statements)
    for r in rows:
        if not r["supported"]:
            reasons.setdefault(r["claim"], []).append(
                f"not entailed by its cited support (entailment {r['entailment']:.2f})"
            )
    rejected = [
        {"claim": i, "text": explanation["claims"][i - 1]["text"], "reasons": why}
        for i, why in sorted(reasons.items())
    ]
    return rejected, rows, result


def run_full_agent(draft_record, package, generator, verifier, source="comparison"):
    """draft_record: the B3 log record of this case (first draft).
    Returns a dict with the final explanation and what happened to it."""
    statements = generator.statements
    draft = draft_record["output"]
    rejected, _, _ = rejected_claims(draft, package, statements, verifier)
    out = {
        "draft_request_sha": draft_record["request_sha"],
        "rejected_round0": rejected,
        "repair_record": None,
        "removed": [],
    }
    expected = "refer" if package["referral"]["refer"] else "no_referral"
    if not rejected:
        out["final"] = {**draft, "recommendation": expected}
        out["rounds"] = 0
        out["recommendation_corrected"] = draft["recommendation"] != expected
        return out

    record = generator.generate(
        package, source=source, repair={"previous": draft, "rejected": rejected}
    )
    out["repair_record"] = {
        k: record.get(k)
        for k in ("time", "request_sha", "model_returned", "tokens", "latency_s", "error")
    }
    out["rounds"] = 1
    if record.get("error"):  # not a valid B4 result; the caller retries later
        out["error"] = record["error"]
        return out
    revised = record["output"]
    still, _, _ = rejected_claims(revised, package, statements, verifier)
    drop = {r["claim"] for r in still}
    out["removed"] = still
    final = dict(revised)
    final["claims"] = [c for i, c in enumerate(revised["claims"], 1) if i not in drop]
    final["recommendation"] = expected  # policy is never overridden by the LLM
    out["final"] = final
    out["recommendation_corrected"] = revised["recommendation"] != expected
    return out
