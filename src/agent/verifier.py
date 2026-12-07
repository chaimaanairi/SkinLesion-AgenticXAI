"""Claim verifier, second layer: is each claim entailed by what it cites?

The first layer (src/agent/checks.py) tests citations mechanically. This layer
tests support: for every claim, the cited case facts are rendered as plain
sentences, the cited evidence statements are added, and a natural language
inference (NLI) model scores whether this premise entails the claim.

The NLI model is independent of the generator (a different model family and
provider, run locally, no API cost). It sees only the claim and its cited
support, never the rest of the case, so a claim that is true but cites the
wrong support is not counted as supported.

The threshold is provisional. It is set on development annotations in Stage 5,
never on test cases; verifier precision, recall and F1 are measured against
human labels.
"""

import re

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.agent.case_package import NAMES
from src.agent.explainer import case_facts

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
# v1: rendered facts, framing removal. v2 (pilot v3 review): "all N" phrasing for
# full counts, a range sentence for cited similarities, and clause splitting
# for compound claims that fail as a whole.
# v3 (Claude dev trial): class names carry their code ("benign keratosis
# (bkl)"), and compound claims are also split at sentence boundaries.
VERIFIER_VERSION = "nli_v3"
CLAUSE = re.compile(
    r"(?<=[a-z0-9%)])\.\s+(?=[A-Z])|;\s+|,\s+(?:and|while|whereas|although|though|but)\s+"
    r"|\s+(?:whereas|while)\s+",
    re.IGNORECASE,
)
THRESHOLD = 0.5  # provisional; fixed on development annotations in Stage 5


MEMBERS = {"densenet201": "DenseNet201", "swinv2": "SwinV2", "vit": "ViT",
           "vit_hybrid": "ViT-hybrid", "xception": "Xception"}


def _pct(v: float) -> str:
    """Exact value as given, with its rounded and percentage forms."""
    return f"{v} (about {v:.2f}, or {100 * v:.2f}%)"


# Attribution framing that adds nothing checkable ("In general literature, X").
FRAMING = re.compile(
    r"^\s*(in general(?: dermatolog\w*)?(?: literature| practice)?|"
    r"(?:the )?(?:general )?(?:dermatological )?literature (?:notes|states|shows|"
    r"reports|describes) that|according to (?:the )?(?:general )?literature)\s*,?\s*",
    re.IGNORECASE,
)


def normalise(claim_text: str) -> str:
    text = FRAMING.sub("", claim_text, count=1)
    return text[:1].upper() + text[1:] if text else claim_text


def render(key: str, value, facts: dict) -> str:
    """One cited case fact as a plain sentence."""
    name = lambda c: f"{NAMES[c]} ({c})" if c in NAMES else c  # noqa: E731
    dn = f"{facts['decision.name']} ({facts['decision.class']})"
    an = f"{facts.get('alternative.name')} ({facts.get('alternative.class')})"
    parts = key.split(".")
    if key == "decision.class" or key == "decision.name":
        return f"The ensemble's decision is {dn}."
    if key == "decision.probability":
        return f"The ensemble probability of the decision, {dn}, is {_pct(value)}."
    if key == "decision.rule":
        return f"The decision was made by the {value} rule."
    if parts[0] == "probabilities":
        return f"The ensemble probability of {name(parts[1])} is {_pct(value)}."
    if key == "confidence":
        return (f"The ensemble confidence, its highest class probability, is "
                f"{_pct(value)}.")
    if parts[0] == "alternative":
        return f"The most likely alternative diagnosis is {an}."
    if parts[0] == "system":
        return value
    if parts[0] == "votes" and parts[1] == "count":
        total = facts["members_total"]
        if value == total:
            return (f"All {total} ensemble members ({value} of {total}) vote for "
                    f"{name(parts[2])}.")
        return f"{value} of the {total} ensemble members vote for {name(parts[2])}."
    if parts[0] == "votes" and parts[1] in MEMBERS:
        return f"Ensemble member {parts[1]} ({MEMBERS[parts[1]]}) votes for {name(value)}."
    if parts[0] == "votes":
        return f"Ensemble member {parts[1]} votes for {name(value)}."
    if key == "votes_for_decision":
        total = facts["members_total"]
        lead = f"All {total} ensemble members ({value} of {total})" if value == total \
            else f"{value} of the {total} ensemble members"
        return f"{lead} vote for the decision, {dn}."
    if key == "members_total":
        return f"The ensemble has {value} members."
    if key == "referral.refer":
        return ("The case is referred." if value
                else "No referral rule fired, so the case is not referred.")
    if parts[0] == "referral" and parts[-1] == "fired":
        return f"Referral rule {parts[1]} {'fired' if value else 'did not fire'}."
    if parts[0] == "referral" and parts[-1] == "reason":
        return f"Referral rule {parts[1]} fired because: {value}"
    if key == "gradcam.explained_class":
        return f"The Grad-CAM map explains the class {name(value)}."
    if key == "gradcam.peak_region":
        return f"The Grad-CAM map peaks in the {value} of the image."
    if key == "gradcam.top10_mass":
        return f"{_pct(value)} of the Grad-CAM map lies in its top 10% of pixels."
    if key == "gradcam.border_mass":
        return f"{_pct(value)} of the Grad-CAM map lies at the image border."
    if key == "similar.available":
        return ("Similar development cases are available." if value
                else "No similar cases are available for this image.")
    if parts[0] == "similar" and parts[1] == "count":
        n = sum(1 for k in facts if k.endswith(".diagnosis") and k.startswith("similar."))
        if value == n:
            return (f"All {n} of the {n} most similar development cases are "
                    f"{name(parts[2])}.")
        return f"{value} of the {n} most similar development cases are {name(parts[2])}."
    if parts[0] == "similar" and parts[-1] == "diagnosis":
        return f"Similar case {parts[1]} has a confirmed diagnosis of {name(value)}."
    if parts[0] == "similar" and parts[-1] == "similarity":
        return f"Similar case {parts[1]} has a similarity of {value}."
    return f"{key} is {value}."


def premise(claim: dict, facts: dict, statements: dict) -> str:
    sentences = [render(k, facts[k], facts) for k in claim["case_fields"] if k in facts]
    sims = [facts[k] for k in claim["case_fields"]
            if k.startswith("similar.") and k.endswith(".similarity") and k in facts]
    if len(sims) >= 2:
        sentences.append(f"The similarities of these similar cases range from "
                         f"{min(sims)} to {max(sims)}.")
    sentences += [statements[i]["text"].strip() for i in claim["evidence_ids"]
                  if i in statements]
    return " ".join(dict.fromkeys(sentences))  # drop repeated sentences


class Verifier:
    def __init__(self, device: str = "cpu", model: str = NLI_MODEL,
                 threshold: float = THRESHOLD):
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model)
        self.model.to(device).eval()
        self.device = device
        self.model_id = model
        self.threshold = threshold
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail = labels["entailment"]
        self.contra = labels.get("contradiction")

    @torch.no_grad()
    def scores(self, premises: list[str], hypotheses: list[str]) -> list[dict]:
        out = []
        for start in range(0, len(premises), 8):
            batch = self.tokenizer(
                premises[start:start + 8], hypotheses[start:start + 8],
                truncation="only_first", max_length=512, padding=True,
                return_tensors="pt",
            ).to(self.device)
            probs = self.model(**batch).logits.float().softmax(-1).cpu()
            for p in probs:
                out.append({
                    "entailment": round(float(p[self.entail]), 4),
                    "contradiction": round(float(p[self.contra]), 4)
                    if self.contra is not None else None,
                })
        return out

    def verify(self, explanation: dict, package: dict, statements: dict) -> list[dict]:
        """Per-claim support verdicts. Claims citing nothing are unsupported."""
        facts = case_facts(package)
        claims = explanation["claims"]
        texts = [premise(c, facts, statements) for c in claims]
        scored = [i for i, t in enumerate(texts) if t]
        results = self.scores([texts[i] for i in scored],
                              [normalise(claims[i]["text"]) for i in scored])
        by_index = dict(zip(scored, results, strict=True))
        # A compound claim that fails as a whole is accepted only if every
        # clause is entailed by the same cited support.
        parts = {}
        for i in scored:
            if by_index[i]["entailment"] >= self.threshold:
                continue
            clauses = [c.strip(" ,.") for c in CLAUSE.split(normalise(claims[i]["text"]))]
            clauses = [c[:1].upper() + c[1:] + "." for c in clauses if len(c.split()) >= 3]
            if len(clauses) >= 2:
                parts[i] = clauses
        flat = [(i, c) for i, cl in parts.items() for c in cl]
        if flat:
            clause_scores = self.scores([texts[i] for i, _ in flat], [c for _, c in flat])
            for (i, _), s in zip(flat, clause_scores, strict=True):
                parts.setdefault(("min", i), 1.0)
                parts[("min", i)] = min(parts[("min", i)], s["entailment"])
        rows = []
        for i, c in enumerate(claims):
            s = dict(by_index.get(i, {"entailment": 0.0, "contradiction": None}))
            clause_min = parts.get(("min", i))
            if clause_min is not None and clause_min > s["entailment"]:
                s["entailment_whole"] = s["entailment"]
                s["entailment"] = round(clause_min, 4)
            rows.append({
                "claim": i + 1,
                "kind": c["kind"],
                "text": c["text"],
                "premise": texts[i],
                **s,
                "split": clause_min is not None,
                "supported": s["entailment"] >= self.threshold,
                "verifier_version": VERIFIER_VERSION,
            })
        return rows
