"""Agentic AI Lab: B1-B4 on the same case, from the saved Stage 5 run."""

import pandas as pd
import streamlit as st

from app.ui import artifacts as A
from app.ui import components as C
from app.ui.theme import CLASS_NAMES, SYSTEM_NAMES, callout, cards, esc, footer, hero, pct, pill, raw, section

hero("Agentic AI laboratory", "Four ways to <span>explain</span> the same case",
     "Each system adds one component to the one before. Everything on this page is replayed from the saved "
     "Stage 5 run (200 test cases, Claude Sonnet 5.5): no model or API call is made here.")

records = A.stage5_records()
claims = A.stage5_claims()
if not records or claims is None:
    st.error("Saved Stage 5 outputs not found (experiments/agent/comparison/stage5).")
    st.stop()

section("The four systems")
cards([
    {"label": "B1", "value": "Case facts only", "note": "Short prompt, free-text claims, no evidence and no citations. "
     "Shows what the model says when it is not asked to ground anything."},
    {"label": "B2", "value": "+ full evidence", "note": "Generator prompt v4, all 40 evidence statements offered, every "
     "claim must cite facts or evidence."},
    {"label": "B3", "value": "+ selected evidence", "note": "Same as B2, but only the statements for the decided class, "
     "the alternative and general ones are offered."},
    {"label": "B4", "value": "+ verify & repair", "note": "B3 draft → deterministic checks + NLI verifier → one repair "
     "round → claims still rejected are removed; recommendation set by policy.", "tone": "accent"},
], columns=4)

raw("""<div class="sx-journey" style="margin-top:16px">
<div class="sx-step"><div class="n">1</div><div class="t">Generate</div><div class="d">B3 draft with cited claims</div></div><div class="sx-arrow">→</div>
<div class="sx-step"><div class="n">2</div><div class="t">Inspect claims</div><div class="d">Split into one sentence per claim</div></div><div class="sx-arrow">→</div>
<div class="sx-step"><div class="n">3</div><div class="t">Check rules / NLI</div><div class="d">Citations valid? Sources entail the claim?</div></div><div class="sx-arrow">→</div>
<div class="sx-step"><div class="n">4</div><div class="t">Repair if needed</div><div class="d">Rejected claims and reasons go back once</div></div><div class="sx-arrow">→</div>
<div class="sx-step on"><div class="n">5</div><div class="t">Final explanation</div><div class="d">Still-rejected claims removed</div></div>
</div>""")
callout("B4's 100% verifier-supported rate is produced by its own acceptance and removal mechanism. It is not an "
        "independent measure of factual correctness; the LLM-judge labels below and on Research Results are.")

section("Who judges what", "Four different instruments appear in this project. They are not interchangeable.")
C.method_legend()

# ---- case picker ----
section("Compare on one case", "Curated cases first; any of the 200 Stage 5 cases can be chosen.")
cases = A.stage5_cases()
truth = dict(zip(cases["image_id"], cases["dx"])) if cases is not None else {}
curated = {c["id"]: c for c in A.demo_cases()}
all_ids = sorted({i for i, _ in records})
ordered = [i for i in curated if i in all_ids] + [i for i in all_ids if i not in curated]


def label(i):
    tag = f" · {curated[i]['role']}" if i in curated else ""
    return f"{i} · label {truth.get(i, '?')}{tag}"


image_id = st.selectbox("Stage 5 case", ordered, format_func=label)
pkg = A.package(image_id)
if image_id in curated:
    raw(f'<div class="sx-note" style="margin-bottom:8px">{esc(curated[image_id]["why"])}</div>')

left, right = st.columns([1, 2])
with left:
    C.section_image(A.image_path(image_id), f"{image_id} · dataset label {CLASS_NAMES.get(truth.get(image_id), '?')}")
with right:
    if pkg:
        C.decision_header(pkg, truth.get(image_id))
        C.votes_strip(pkg["member_votes"], pkg["decision"]["class"])
        st.markdown("")
        C.referral_pathway(pkg)

# ---- per-system comparison ----
judge = A.judge_labels()
jmap = {}
if judge is not None:
    for _, r in judge[judge["image_id"] == image_id].iterrows():
        jmap[(r["system"], int(r["claim"]))] = (r["judge"], r["reason"])
JUDGE_TONE = {"S": "violet", "P": "amber", "U": "red"}

case_claims = claims[claims["image_id"] == image_id]
summary = []
for sysname in ["b1", "b2", "b3", "b4"]:
    c = case_claims[case_claims["system"] == sysname]
    nli = c["supported_nli"].dropna()
    summary.append({
        "System": SYSTEM_NAMES[sysname],
        "Claims": len(c),
        "Check errors": int((c["check_errors"] != "").sum()) if sysname != "b1" else "n/a",
        "NLI-supported": pct(nli.astype(bool).mean(), 0) if len(nli) else "n/a (no citations)",
        "In judge sample": sum(1 for (s, _) in jmap if s == sysname),
    })
st.dataframe(pd.DataFrame(summary), hide_index=True, use_container_width=True)

tabs = st.tabs([SYSTEM_NAMES[s] for s in ["b1", "b2", "b3", "b4"]])
for tab, sysname in zip(tabs, ["b1", "b2", "b3", "b4"]):
    with tab:
        rec = records.get((image_id, sysname))
        if not rec:
            st.info("No saved output for this system and case.")
            continue
        out = rec.get("output") or (rec.get("agent") or {}).get("final")
        if sysname == "b4":
            agent = rec["agent"]
            draft_rec = records.get((image_id, "b3"))
            rej = {r["claim"]: r for r in agent["rejected_round0"]}
            cols = st.columns(2)
            with cols[0]:
                st.markdown("##### Draft (the B3 output) after verification")
                for i, cl in enumerate(draft_rec["output"]["claims"], 1):
                    if i in rej:
                        C.claim_card(cl["text"], cl, [pill("rejected: " + "; ".join(rej[i]["reasons"]), "red")], "rej", i)
                    else:
                        C.claim_card(cl["text"], cl, [pill("accepted", "teal")], "ok", i)
            with cols[1]:
                st.markdown(f"##### Final after {agent['rounds']} repair round(s)")
                raw(f"<p><b>{esc(agent['final']['summary'])}</b></p>")
                for i, cl in enumerate(agent["final"]["claims"], 1):
                    badges = [pill("kept", "teal")]
                    if (sysname, i) in jmap:
                        lab, why = jmap[(sysname, i)]
                        badges.append(pill(f"LLM judge: {lab}", JUDGE_TONE.get(lab, "muted")))
                    C.claim_card(cl["text"], cl, badges, "ok", i)
                for r in agent["removed"]:
                    C.claim_card(r["text"], None, [pill("removed: " + "; ".join(r["reasons"]), "red")], "removed")
                raw(f'<div class="sx-note">Recommendation (set by policy): <b>{esc(agent["final"]["recommendation"])}</b></div>')
            final_claims = agent["final"]["claims"]
        else:
            raw(f"<p><b>{esc(out['summary'])}</b></p>")
            for i, cl in enumerate(out["claims"], 1):
                row = case_claims[(case_claims["system"] == sysname) & (case_claims["claim"] == i)]
                badges, state = [], ""
                if sysname == "b1":
                    badges.append(pill("not verifiable: no citations", "muted"))
                elif len(row):
                    r = row.iloc[0]
                    if r["check_errors"]:
                        badges.append(pill(f"check error: {r['check_errors']}", "red"))
                        state = "rej"
                    if pd.notna(r["supported_nli"]):
                        ok = bool(r["supported_nli"])
                        badges.append(pill(f"NLI {'supported' if ok else 'rejected'} {r['entailment']:.2f}",
                                           "teal" if ok else "red"))
                        state = state or ("ok" if ok else "rej")
                if (sysname, i) in jmap:
                    lab, why = jmap[(sysname, i)]
                    badges.append(pill(f"LLM judge: {lab}", JUDGE_TONE.get(lab, "muted")))
                C.claim_card(cl["text"], cl if sysname != "b1" else {"kind": cl.get("kind")}, badges, state, i)
            raw(f'<div class="sx-note"><i>Uncertainty:</i> {esc(out.get("uncertainty", ""))} · '
                f'<i>Recommendation:</i> {esc(out.get("recommendation", ""))}</div>')
            final_claims = out["claims"]
        judged = [(k, v) for k, v in jmap.items() if k[0] == sysname]
        if judged:
            with st.expander(f"LLM-judge reasons for the {len(judged)} sampled claim(s) of {sysname.upper()}"):
                for (s_, n), (lab, why) in sorted(judged):
                    st.markdown(f"- Claim {n} · **{lab}** · {why}")
        if sysname != "b1" and pkg:
            with st.expander("Evidence trace: the exact values and statements each claim cites"):
                C.evidence_trace(final_claims, pkg)

raw('<div class="sx-note" style="margin-top:10px">Judge labels: S supported, P partly supported (correct core, '
    'something added), U unsupported. Only 150 of about 6,300 claims were judged, so most claims carry no judge label.</div>')
footer()
