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
THRESHOLD = 0.5  # provisional; fixed on development annotations in Stage 5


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
    name = lambda c: NAMES.get(c, c)  # noqa: E731
    parts = key.split(".")
    if key == "decision.class" or key == "decision.name":
        return f"The ensemble's decision is {facts['decision.name']}."
    if key == "decision.probability":
        return f"The ensemble probability of the decision, {facts['decision.name']}, is {_pct(value)}."
    if key == "decision.rule":
        return f"The decision was made by the {value} rule."
    if parts[0] == "probabilities":
        return f"The ensemble probability of {name(parts[1])} is {_pct(value)}."
    if key == "confidence":
        return (f"The ensemble confidence, its highest class probability, is "
                f"{_pct(value)}.")
    if parts[0] == "alternative":
        return f"The most likely alternative diagnosis is {facts['alternative.name']}."
    if parts[0] == "system":
        return value
    if parts[0] == "votes" and parts[1] == "count":
        return (f"{value} of the {facts['members_total']} ensemble members vote for "
                f"{name(parts[2])}.")
    if parts[0] == "votes":
        return f"Ensemble member {parts[1]} votes for {name(value)}."
    if key == "votes_for_decision":
        return (f"{value} of the {facts['members_total']} ensemble members vote for "
                f"the decision, {facts['decision.name']}.")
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
        return f"{value} of the {n} most similar development cases are {name(parts[2])}."
    if parts[0] == "similar" and parts[-1] == "diagnosis":
        return f"Similar case {parts[1]} has a confirmed diagnosis of {name(value)}."
    if parts[0] == "similar" and parts[-1] == "similarity":
        return f"Similar case {parts[1]} has a similarity of {value}."
    return f"{key} is {value}."


def premise(claim: dict, facts: dict, statements: dict) -> str:
    sentences = [render(k, facts[k], facts) for k in claim["case_fields"] if k in facts]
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
        rows = []
        for i, c in enumerate(claims):
            s = by_index.get(i, {"entailment": 0.0, "contradiction": None})
            rows.append({
                "claim": i + 1,
                "kind": c["kind"],
                "text": c["text"],
                "premise": texts[i],
                **s,
                "supported": s["entailment"] >= self.threshold,
            })
        return rows
