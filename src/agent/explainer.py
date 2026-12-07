"""Explanation generator (Stage 4).

Turns a case package (src/agent/case_package.py) into a structured explanation
with an LLM. The LLM never receives the image: it receives the case facts
(the package flattened to fixed keys), the evidence statements selected for
the case, and the referral policy. Every claim must cite case-fact keys or
evidence IDs, so the verifier (src/agent/checks.py, then an independent judge)
can test each one.

The design is model-agnostic: the provider call is isolated in _call_gemini.
Every call is logged with the model ID (requested and returned), prompt file
and hash, evidence version, package hash, tokens, latency and raw response.

The API key is read from .env (GEMINI_API_KEY), which Git ignores.
"""

import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ValidationError

from src import config

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
EVIDENCE = config.ROOT / "evidence" / "evidence_base.yaml"
LOG = config.ROOT / "experiments" / "agent" / "generator_log.jsonl"

# Stage 5 generator: Claude Sonnet 5.5 (decision D-P4-05). The Gemini pilot
# (D-P4-04) used gemini-3.6-flash; that provider stays available for reference.
PROVIDERS = {
    # Sonnet 5.5 rejects sampling parameters (temperature, top_p, top_k), so
    # none is sent; thinking is adaptive by default and its tokens are billed
    # as output. Effort is pinned so that the run is comparable throughout.
    "anthropic": {"model": "claude-sonnet-5-5", "key": "ANTHROPIC_API_KEY",
                  # USD per million tokens, Claude pricing page (2026-12-01)
                  "price_input": 2.0, "price_output": 10.0, "temperature": None,
                  "effort": "medium"},
    "google": {"model": "gemini-3.6-flash", "key": "GEMINI_API_KEY",
               # Gemini pricing page (2026-12-01); output includes thinking
               "price_input": 1.5, "price_output": 7.5, "temperature": None},
}

GENERATOR = {
    "provider": "anthropic",
    "model": PROVIDERS["anthropic"]["model"],
    "prompt": "generator_v4",
    # Stage 5 comparisons (src/agent/variants.py) change these two:
    "evidence": "selected",  # selected for the case | all | none
    "schema": "cited",  # cited claims | free claims (no citations)
    "variant": "agent",
    # Claude: temperature 0. Gemini: provider default (Google advises against
    # lowering it for Gemini 3). Outputs are logged, never re-generated.
    "temperature": PROVIDERS["anthropic"]["temperature"],
    "seed": 0,
    "max_output_tokens": 8000,
    "effort": PROVIDERS["anthropic"]["effort"],
    "price_input": PROVIDERS["anthropic"]["price_input"],
    "price_output": PROVIDERS["anthropic"]["price_output"],
}


def settings_for(provider: str, **overrides) -> dict:
    """Generator settings for a provider, with its model, prices, temperature."""
    p = PROVIDERS[provider]
    base = {**GENERATOR, "provider": provider, "model": p["model"],
            "temperature": p["temperature"], "price_input": p["price_input"],
            "price_output": p["price_output"]}
    return {**base, **overrides}


def inline_schema(model) -> dict:
    """Pydantic JSON schema with $defs inlined and every object closed
    (additionalProperties false), as strict JSON outputs require."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(defs[node["$ref"].split("/")[-1]])
            out = {k: resolve(v) for k, v in node.items() if k != "title"}
            if out.get("type") == "object":
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)

REFERRAL_POLICY = (
    "A case is referred if any rule fires. "
    "R1_malignant: the decision is melanoma, basal cell carcinoma or actinic "
    "keratosis / intraepithelial carcinoma. "
    "R2_escalation: at least one of the five members votes melanoma, but the "
    "decision is not melanoma. "
    "R3_uncertain: the ensemble confidence is below the frozen threshold. "
    "R4_nevus: all five members vote nevus and the decision is nevus, but the "
    "confidence is below the frozen nevus threshold. "
    "The thresholds were fixed on development data before any test image was used."
)


class Claim(BaseModel):
    text: str
    kind: Literal["case", "evidence", "policy", "limitation"]
    case_fields: list[str]
    evidence_ids: list[str]


class Explanation(BaseModel):
    summary: str
    claims: list[Claim]
    uncertainty: str
    recommendation: Literal["refer", "no_referral"]


class FreeClaim(BaseModel):
    text: str
    kind: Literal["case", "evidence", "policy", "limitation"]


class FreeExplanation(BaseModel):
    """Baseline B1: the same structure without citations."""

    summary: str
    claims: list[FreeClaim]
    uncertainty: str
    recommendation: Literal["refer", "no_referral"]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


SYSTEM_FACTS = {
    "system.input": "The explanation generator receives only the model outputs; "
    "it does not see the image.",
    "system.similar_cases": "Similar cases are development images whose model "
    "features are closest to this image; they are context, not proof of the "
    "diagnosis.",
    "system.gradcam": "The Grad-CAM map shows where the classifiers' evidence for "
    "the decision is concentrated in the image, not which dermoscopic structures "
    "they used.",
    "system.decision_rule": "The decision is the class with the highest "
    "probability, except that melanoma is assigned when its probability reaches "
    "the frozen melanoma threshold.",
    "system.prototype": "The system is a research prototype trained on "
    "dermoscopic images; it is not a validated clinical tool.",
}


def case_facts(package: dict) -> dict:
    """Flatten the package into fixed keys with scalar values, plus the fixed
    system facts."""
    f = {
        "decision.class": package["decision"]["class"],
        "decision.name": package["decision"]["name"],
        "decision.rule": package["decision"]["rule"],
        "decision.probability": package["probabilities"][package["decision"]["class"]],
    }
    for c, p in package["probabilities"].items():
        f[f"probabilities.{c}"] = p
    f["confidence"] = package["confidence"]
    f["alternative.class"] = package["most_likely_alternative"]["class"]
    f["alternative.name"] = package["most_likely_alternative"]["name"]
    for m, v in package["member_votes"].items():
        f[f"votes.{m}"] = v
    for c in sorted(set(package["member_votes"].values())):
        f[f"votes.count.{c}"] = sum(v == c for v in package["member_votes"].values())
    f["votes_for_decision"] = package["votes_for_decision"]
    f["members_total"] = len(package["member_votes"])
    f["referral.refer"] = package["referral"]["refer"]
    for r in package["referral"]["rules"]:
        f[f"referral.{r['rule']}.fired"] = r["fired"]
        if r["fired"]:
            f[f"referral.{r['rule']}.reason"] = r["reason"]
    for k, v in package["gradcam"].items():
        f[f"gradcam.{k}"] = v
    similar = package.get("similar_cases")
    f["similar.available"] = bool(similar)
    if similar:
        counts: dict[str, int] = {}
        for i, s in enumerate(similar, start=1):
            f[f"similar.{i}.diagnosis"] = s["diagnosis"]
            f[f"similar.{i}.similarity"] = s["similarity"]
            counts[s["diagnosis"]] = counts.get(s["diagnosis"], 0) + 1
        for dx, n in sorted(counts.items()):
            f[f"similar.count.{dx}"] = n
    f.update(SYSTEM_FACTS)
    return f


class Generator:
    def __init__(self, settings: dict | None = None, log_path: Path = LOG):
        self.settings = {**GENERATOR, **(settings or {})}
        self.prompt = (PROMPT_DIR / f"{self.settings['prompt']}.md").read_text()
        self.repair_prompt = (PROMPT_DIR / "repair_v1.md").read_text()
        self.schema = (
            FreeExplanation if self.settings["schema"] == "free" else Explanation
        )
        self.evidence = yaml.safe_load(EVIDENCE.read_text())
        self.statements = {s["id"]: s for s in self.evidence["statements"]}
        self.log_path = log_path
        self._client = None

    def offered(self, package: dict) -> list[str]:
        """Evidence IDs offered to the LLM for this case."""
        mode = self.settings["evidence"]
        if mode == "none":
            return []
        if mode == "all":
            return list(self.statements)
        return list(package["evidence_ids"])

    def request(self, package: dict, repair: dict | None = None) -> dict:
        """The exact content sent to the LLM (besides the system prompt)."""
        if self.settings["evidence"] == "none":  # B1: the case output as is
            keep = ("decision", "probabilities", "confidence", "most_likely_alternative",
                    "member_votes", "votes_for_decision", "referral", "gradcam",
                    "similar_cases")
            content = {"case": {k: package[k] for k in keep}}
        else:
            content = {
                "case_facts": case_facts(package),
                "evidence": [
                    {k: self.statements[i][k] for k in ("id", "diagnosis", "type", "text")}
                    for i in self.offered(package)
                ],
                "referral_policy": REFERRAL_POLICY,
            }
        if repair:
            content["previous_explanation"] = repair["previous"]
            content["rejected_claims"] = repair["rejected"]
        return content

    def client(self):
        if self._client is None:
            from dotenv import load_dotenv

            load_dotenv(config.ROOT / ".env")
            key = os.environ[PROVIDERS[self.settings["provider"]]["key"]]
            if self.settings["provider"] == "anthropic":
                import anthropic

                self._client = anthropic.Anthropic(api_key=key, max_retries=4)
            else:
                from google import genai

                self._client = genai.Client(api_key=key)
        return self._client

    def _call(self, content: str, system: str) -> dict:
        """Provider call, normalised to {text, model_returned, tokens}."""
        if self.settings["provider"] == "anthropic":
            return self._call_anthropic(content, system)
        r = self._call_gemini(content, system)
        u = r.usage_metadata
        return {
            "text": r.text,
            "model_returned": getattr(r, "model_version", None),
            "tokens": {"input": getattr(u, "prompt_token_count", None),
                       "output": getattr(u, "candidates_token_count", None),
                       "thinking": getattr(u, "thoughts_token_count", None),
                       "total": getattr(u, "total_token_count", None)},
        }

    def _call_anthropic(self, content: str, system: str) -> dict:
        """Structured JSON output: the reply is constrained to the explanation
        schema (output_config format json_schema) and read from the text block.
        Enum values are lower-cased, since their case is not guaranteed."""
        s = self.settings
        r = self.client().messages.create(
            model=s["model"],
            max_tokens=s["max_output_tokens"],
            system=system,
            messages=[{"role": "user", "content": content}],
            output_config={
                "effort": s.get("effort") or "medium",
                "format": {"type": "json_schema", "schema": inline_schema(self.schema)},
            },
        )
        text = next(b.text for b in r.content if b.type == "text")
        data = json.loads(text)
        data["recommendation"] = str(data.get("recommendation", "")).lower()
        for c in data.get("claims", []):
            c["kind"] = str(c.get("kind", "")).lower()
        return {
            "text": json.dumps(data),
            "model_returned": r.model,
            "stop_reason": r.stop_reason,
            "tokens": {"input": r.usage.input_tokens, "output": r.usage.output_tokens,
                       "thinking": None,
                       "total": r.usage.input_tokens + r.usage.output_tokens},
        }

    def _call_gemini(self, content: str, system: str):
        from google.genai import errors, types

        s = self.settings
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=self.schema,
            temperature=s["temperature"],
            seed=s["seed"],
            max_output_tokens=s["max_output_tokens"],
        )
        for attempt in range(4):
            try:
                return self.client().models.generate_content(
                    model=s["model"], contents=content, config=cfg
                )
            except errors.APIError as e:
                daily = e.code == 429 and "PerDay" in str(e)
                if daily or e.code not in (429, 500, 503) or attempt == 3:
                    raise  # a daily quota will not recover by waiting
                time.sleep(30 * (attempt + 1))

    def generate(self, package: dict, source: str = "app",
                 repair: dict | None = None) -> dict:
        """Generate one explanation, log it, and return the log record.
        With repair = {"previous": output, "rejected": [...]}, the LLM revises a
        previous explanation (full agent, one round)."""
        content = json.dumps(self.request(package, repair), indent=1)
        system = self.prompt + ("\n\n" + self.repair_prompt if repair else "")
        record = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "source": source,
            "image_id": package.get("image_id"),
            "provider": self.settings["provider"],
            "model_requested": self.settings["model"],
            "variant": self.settings["variant"],
            "prompt": self.settings["prompt"] + ("+repair_v1" if repair else ""),
            "prompt_sha": sha(system),
            "evidence_mode": self.settings["evidence"],
            "evidence_version": self.evidence["version"],
            "package_sha": sha(json.dumps(package, sort_keys=True)),
            "request_sha": sha(content),
            "settings": {
                k: self.settings.get(k)
                for k in ("temperature", "effort", "seed", "max_output_tokens")
            },
        }
        start = time.perf_counter()
        try:
            response = self._call(content, system)
        except Exception as e:  # logged, never silently dropped
            record.update(error=f"{type(e).__name__}: {e}", output=None)
            self._log(record)
            return record
        record["latency_s"] = round(time.perf_counter() - start, 2)
        record["model_returned"] = response["model_returned"]
        # True if the provider served a different model than requested.
        record["model_mismatch"] = bool(
            record["model_returned"]
            and not record["model_returned"].startswith(self.settings["model"])
        )
        tokens = response["tokens"]
        record["tokens"] = tokens
        record["cost_usd"] = self._cost(tokens)
        record["raw"] = response["text"]
        try:
            record["output"] = self.schema.model_validate_json(response["text"]).model_dump()
            record["error"] = None
        except (ValidationError, TypeError) as e:
            record["output"] = None
            record["error"] = f"invalid output: {e}"
        self._log(record)
        return record

    def _cost(self, tokens):
        pi, po = self.settings["price_input"], self.settings["price_output"]
        if pi is None or po is None or tokens["input"] is None:
            return None
        out = (tokens["output"] or 0) + (tokens["thinking"] or 0)
        return round((tokens["input"] * pi + out * po) / 1e6, 6)

    def _log(self, record):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
