"""Case package: one image's frozen-model outputs as structured facts (Stage 4).

The package is what the explanation generator will receive; it never receives
the image. It contains the decision and probabilities, the members' votes, the
referral rules that fired (configs/frozen_agent.json, D-P4-03), a summary of
the ensemble Grad-CAM map, similar development cases, and the evidence IDs
relevant to the decision (evidence/evidence_base.yaml).

Two modes:
  - out of fold (development images): the fold models that never saw the
    image, cross-fitted temperatures, and that fold's retrieval gallery (the
    other four folds), exactly as in the Stage 4 analyses;
  - final models (any other image): no similar cases, because no gallery was
    embedded with the final models.
Test images must not be used before the Stage 5 evaluation.
"""

import json

import numpy as np
import torch
import yaml

from src import config
from src.data.training_utils import CLASSES
from src.explainability.gradcam import FROZEN_ENSEMBLE, EnsembleExplainer
from src.explainability.gradcam_oof import (
    FoldExplainer,
    fold_parameters,
    map_statistics,
    oof_tables,
)

AGENT_CONFIG = config.ROOT / "configs" / "frozen_agent.json"
EVIDENCE = config.ROOT / "evidence" / "evidence_base.yaml"
GALLERY_DIR = config.ROOT / "experiments" / "retrieval" / "oof"
FINAL_GALLERY = config.ROOT / "experiments" / "retrieval" / "final" / "gallery_final.npz"
TOP_K = 5
IDX = {c: i for i, c in enumerate(CLASSES)}
NAMES = {
    "akiec": "actinic keratosis / intraepithelial carcinoma",
    "bcc": "basal cell carcinoma",
    "bkl": "benign keratosis",
    "df": "dermatofibroma",
    "mel": "melanoma",
    "nv": "melanocytic nevus",
    "vasc": "vascular lesion",
}


def decide(probs: np.ndarray, mel_threshold) -> tuple[str, str]:
    """Frozen decision rule: argmax, melanoma if p(mel) >= threshold."""
    if mel_threshold is not None and probs[IDX["mel"]] >= float(mel_threshold):
        rule = "argmax" if probs.argmax() == IDX["mel"] else "melanoma threshold"
        return "mel", rule
    return CLASSES[int(probs.argmax())], "argmax"


def referral_rules(decision, probs, votes, cfg) -> list[dict]:
    rules = cfg["referral_rules"]
    conf = float(probs.max())
    n_mel = sum(v == "mel" for v in votes.values())
    all_nv = all(v == "nv" for v in votes.values())
    t_conf = rules["R3_uncertain"]["t_conf"]
    t_nv = rules["R4_nevus"]["t_nv"]
    return [
        {
            "rule": "R1_malignant",
            "fired": decision in rules["R1_malignant"]["classes"],
            "reason": f"The decision ({NAMES[decision]}) is a malignant or "
            "premalignant class that needs biopsy or treatment.",
        },
        {
            "rule": "R2_escalation",
            "fired": n_mel > 0 and decision != "mel",
            "reason": f"{n_mel} of {len(votes)} ensemble members vote melanoma, "
            f"although the decision is {NAMES[decision]}.",
        },
        {
            "rule": "R3_uncertain",
            "fired": conf < t_conf,
            "reason": f"Ensemble confidence {conf:.2f} is below the referral "
            f"threshold {t_conf:.2f}.",
        },
        {
            "rule": "R4_nevus",
            "fired": all_nv and decision == "nv" and conf < t_nv,
            "reason": f"All members vote nevus, but confidence {conf:.2f} is below "
            f"{t_nv:.2f}, the range where unanimous nevus errors (mostly "
            "melanomas) concentrate.",
        },
    ]


def peak_region(ens_map, common) -> str:
    rows = np.where(common.any(axis=1))[0]
    cols = np.where(common.any(axis=0))[0]
    region = np.nan_to_num(ens_map[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1])
    r, c = np.unravel_index(int(region.argmax()), region.shape)
    vertical = ("upper", "middle", "lower")[min(2, 3 * r // region.shape[0])]
    horizontal = ("left", "centre", "right")[min(2, 3 * c // region.shape[1])]
    return (
        "centre"
        if (vertical, horizontal) == ("middle", "centre")
        else (f"{vertical} {horizontal}")
    )


class CaseBuilder:
    """Builds case packages with the out-of-fold models of one fold, or the
    final models when fold is None."""

    def __init__(self, fold: int | None = None, device: str = "cpu",
                 load_gallery: bool = True):
        frozen = json.loads(FROZEN_ENSEMBLE.read_text())["ensemble"]
        self.cfg = json.loads(AGENT_CONFIG.read_text())
        self.evidence = yaml.safe_load(EVIDENCE.read_text())
        self.mel_threshold = self.cfg["decision"]["mel_threshold"]
        self.fold = fold
        members = list(frozen["members"])
        if fold is None:
            self.explainer = EnsembleExplainer(device)
            self.gallery = None
            if load_gallery and FINAL_GALLERY.exists():
                # development images embedded with the final models
                data = np.load(FINAL_GALLERY)
                self.gallery_ids = [str(i) for i in data["image_ids"]]
                self.gallery = {m: data[m].astype(np.float32) for m in members}
                self.labels = oof_tables(members)[members[0]]["true"]
        else:
            weights = np.asarray(frozen["weights"], dtype=np.float64)
            tables = oof_tables(members)
            member_t, ens_t = fold_parameters(members, tables, weights)
            self.explainer = FoldExplainer(fold, member_t, ens_t, device)
            data = np.load(GALLERY_DIR / f"gallery_fold{fold}.npz")
            self.gallery_ids = [str(i) for i in data["image_ids"]]
            self.gallery = {m: data[m].astype(np.float32) for m in members}
            self.labels = tables[members[0]]["true"]
        self.members = self.explainer.members

    def embed(self, image) -> dict:
        out = {}
        with torch.no_grad():
            for name in self.members:
                model = self.explainer.models[name]
                x = self.explainer.transforms[name](image.copy()).unsqueeze(0)
                x = x.to(self.explainer.device)
                feats = model.forward_head(model.forward_features(x), pre_logits=True)
                feats = feats.float().cpu().numpy()[0]
                out[name] = feats / np.linalg.norm(feats)
        return out

    def similar_cases(self, image) -> list[dict]:
        query = self.embed(image)
        sims = np.mean([self.gallery[m] @ query[m] for m in self.members], axis=0)
        top = np.argsort(-sims)[:TOP_K]
        return [
            {
                "image_id": self.gallery_ids[i],
                "diagnosis": self.labels.loc[self.gallery_ids[i]],
                "similarity": round(float(sims[i]), 3),
            }
            for i in top
        ]

    def evidence_ids(self, decision: str, alternative: str) -> list[str]:
        wanted = {"all", decision, alternative}
        return [
            s["id"] for s in self.evidence["statements"] if s["diagnosis"] in wanted
        ]

    def build(self, image, image_id: str | None = None):
        """Return (package, maps). The package is JSON-serialisable."""
        _, probs = self.explainer.predict(image)
        decision, decision_rule = decide(probs, self.mel_threshold)
        result = self.explainer.explain(image, target_class=IDX[decision])
        votes = {m: CLASSES[int(p.argmax())] for m, p in result["member_probs"].items()}
        alternative = next(
            CLASSES[i] for i in np.argsort(-probs) if CLASSES[i] != decision
        )
        rules = referral_rules(decision, probs, votes, self.cfg)
        stats = map_statistics(result["ensemble_map"], result["common_region"])
        package = {
            "image_id": image_id,
            "mode": "out-of-fold" if self.fold is not None else "final models",
            "fold": self.fold,
            "decision": {
                "class": decision,
                "name": NAMES[decision],
                "rule": decision_rule,
            },
            "probabilities": {
                c: round(float(p), 4) for c, p in zip(CLASSES, probs, strict=True)
            },
            "confidence": round(float(probs.max()), 4),
            "most_likely_alternative": {
                "class": alternative,
                "name": NAMES[alternative],
            },
            "member_votes": votes,
            "votes_for_decision": sum(v == decision for v in votes.values()),
            "referral": {"refer": any(r["fired"] for r in rules), "rules": rules},
            "gradcam": {
                "explained_class": decision,
                "peak_region": peak_region(
                    result["ensemble_map"], result["common_region"]
                ),
                "top10_mass": round(stats["top10_mass"], 3),
                "border_mass": round(stats["border_mass"], 3),
            },
            "similar_cases": self.similar_cases(image) if self.gallery else None,
            "evidence_ids": self.evidence_ids(decision, alternative),
            "versions": {
                "ensemble_config": str(FROZEN_ENSEMBLE.relative_to(config.ROOT)),
                "agent_config_frozen_at": self.cfg["frozen_at"],
                "evidence_base": self.evidence["version"],
            },
        }
        maps = {
            "ensemble": result["ensemble_map"],
            "members": result["member_maps"],
            "member_probs": result["member_probs"],
        }
        return package, maps
