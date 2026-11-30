"""The four systems compared in Stage 5 (H2).

All four use the same pinned model, the same output structure (claims) and the
same cases, so each step isolates one component:
  B1 basic       the case output as given, a plain prompt, no evidence, no
                 citations
  B2 fixed       the agent prompt and case facts, with the whole evidence base
                 instead of the evidence selected for the case
  B3 agent       the agent without verification (prompt generator_v3, evidence
                 selected for the case, claim-level citations)
  B4 full agent  B3, then deterministic checks and the NLI verifier; rejected
                 claims go back to the generator once with the reasons; claims
                 still rejected after that round are removed and recorded

B1 vs B2: evidence and citations. B2 vs B3: evidence selection.
B3 vs B4: verification and repair. B4 reuses the B3 output of the same case
as its first draft, so the two differ only in what happens after generation.
"""

VARIANTS = {
    "b1": {"prompt": "baseline_b1", "evidence": "none", "schema": "free",
           "variant": "b1"},
    "b2": {"prompt": "generator_v3", "evidence": "all", "schema": "cited",
           "variant": "b2"},
    "b3": {"prompt": "generator_v3", "evidence": "selected", "schema": "cited",
           "variant": "b3"},
    "b4": {"prompt": "generator_v3", "evidence": "selected", "schema": "cited",
           "variant": "b4"},
}
