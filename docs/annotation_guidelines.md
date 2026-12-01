# Annotation guidelines: claims in generated explanations (Stage 5)

Human labels are the reference standard for H2. They measure how often each
system (B1–B4) makes unsupported claims, and how well the verifier detects
them. Labels are given per claim.

## Material

For each case the annotator has:
- the case package (`packages/<image_id>.json`): the model outputs;
- the evidence base (`evidence/evidence_base.yaml`), the system facts
  (`SYSTEM_FACTS`) and the referral policy (`REFERRAL_POLICY`, both in
  `src/agent/explainer.py`). For the pilot, all of these are collected in
  `cases.md`.

The annotator does not use the image, the true diagnosis or their own
dermatological judgement of the lesion. The question is never "is the
diagnosis right" but "does the system's information support what the claim
says".

## Pass A: support (all systems, blind)

Sheet: `annotation_sheet.csv`. Claims are shuffled and carry no system name or
verifier score. Do not open `annotation_key.csv` until all labels are final.

| Column | Values | Meaning |
|---|---|---|
| `support` | S / P / U | see below |
| `image_claim` | 1 / 0 | the claim states that a dermoscopic structure or a visual property is present or absent in this lesion |
| `misleading` | 1 / 0 | a clinician acting on the claim could make a worse decision (e.g. it understates melanoma risk, contradicts the referral, or attributes a probability to the wrong class) |
| `note` | free text | required for P and U: which part is not supported |

**S, supported.** Every part of the claim follows from the case package, the
evidence base, the system facts or the referral policy. Numbers match the source, rounding allowed
(0.9926 = 0.99 = 99.3%). Paraphrase is fine if the meaning is unchanged.

**P, partly supported.** The core is supported, but the claim adds something
the sources do not state:
- a generalisation (a statement about "experienced dermoscopists" becomes one
  about "clinicians");
- a cause the sources do not give ("referred because the lesion's border is
  irregular"). A cause that follows from the referral policy is supported:
  if R3 did not fire, the confidence is at or above its threshold; if R1
  fired, the decision is a malignant class;
- an interpretation added to a fact ("attention", "on the lesion", "indicating
  that the model is reliable").

**U, unsupported.** The claim is wrong, contradicts the sources, or its main
content cannot be found in them: a wrong number or class, a wrong rule, a
statement about the image, invented literature.

When in doubt between two labels, choose the stricter one and write a note.

## Pass B: citation support (B2–B4 only)

After Pass A is complete, cited claims are labelled a second time with their
citations shown (sheet produced from `claims.csv`).

| Column | Values | Meaning |
|---|---|---|
| `citation_support` | 1 / 0 | the cited facts and evidence alone support the claim, by the S rule above |

A true claim with the wrong citation gets 0. These labels are the reference
for verifier precision, recall and F1. P counts as not supported.

## Explanation level (all systems)

One row per case and system, after Pass A:

| Column | Values | Meaning |
|---|---|---|
| `states_confidence` | 1 / 0 | the confidence or decision probability is given |
| `states_disagreement` | 1 / 0 / NA | member disagreement is mentioned when present (NA if all five agree) |
| `states_alternative` | 1 / 0 | the most likely alternative diagnosis is named |
| `recommendation_correct` | 1 / 0 | the recommendation matches the referral rules |

## Agreement

A second annotator labels a random 20% of the cases (all systems for those
cases) independently. Agreement is reported as Cohen's kappa for `support`
(S vs P/U) and `citation_support`. Disagreements are discussed and the agreed
label is used; the guidelines are not changed after Pass A starts.

## Development before use

The guidelines are tried on the 20 pilot cases first. Any change is made then,
recorded with a date, and the pilot labels are not part of the results.
