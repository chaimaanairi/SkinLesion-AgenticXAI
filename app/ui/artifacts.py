"""Read-only access to the frozen research artifacts.

These loaders never import torch or call an API, so every page built on them
(Overview, Agentic Lab, Results, Architecture, Limitations, Presentation) works
without the models and without network access. Numbers shown in the app are
read from these files, never typed in by hand.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STAGE5 = ROOT / "experiments" / "agent" / "stage5"
ANALYSIS = STAGE5 / "analysis"
ANNOTATION = STAGE5 / "annotation"
PACKAGES = STAGE5 / "packages"
RUN = ROOT / "experiments" / "agent" / "comparison" / "stage5"
TEST_METRICS = ROOT / "experiments" / "test" / "ensemble" / "test_metrics.json"
EXTERNAL = ROOT / "experiments" / "external" / "isic2018" / "results" / "isic2018_results.json"
EVIDENCE = ROOT / "evidence" / "evidence_base.yaml"
FROZEN_ENSEMBLE = ROOT / "configs" / "frozen_ensemble.json"
FROZEN_MEMBERS = ROOT / "configs" / "frozen_phase2b.json"
FROZEN_AGENT = ROOT / "configs" / "frozen_agent.json"
CLASS_DISTRIBUTION = ROOT / "docs" / "data_audit" / "class_distribution.csv"
DEMO_CASES = ROOT / "app" / "demo_cases.json"
DEMO_ASSETS = ROOT / "app" / "assets" / "demo"
RAW_IMAGES = ROOT / "data" / "raw"


def exists(path: Path) -> bool:
    return Path(path).exists()


@st.cache_data
def analysis_table(name: str) -> pd.DataFrame | None:
    path = ANALYSIS / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def json_file(path: str) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def stage5_records() -> dict:
    """{(image_id, variant): record} from results.jsonl (B1-B4 outputs)."""
    out = {}
    path = RUN / "results.jsonl"
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[(r["image_id"], r["variant"])] = r
    return out


@st.cache_data
def stage5_claims() -> pd.DataFrame | None:
    path = RUN / "claims.csv"
    if not path.exists():
        return None
    c = pd.read_csv(path, dtype={"evidence_ids": str, "case_fields": str, "check_errors": str})
    for col in ("evidence_ids", "case_fields", "check_errors"):
        c[col] = c[col].fillna("")
    return c


@st.cache_data
def run_config() -> dict | None:
    return json_file(str(RUN / "run_config.json"))


@st.cache_data
def stage5_cases() -> pd.DataFrame | None:
    path = STAGE5 / "cases.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def package(image_id: str) -> dict | None:
    return json_file(str(PACKAGES / f"{image_id}.json"))


@st.cache_data
def judge_labels() -> pd.DataFrame | None:
    """LLM-judge labels of the 150-claim sample, joined to system and claim number."""
    key, judge = ANNOTATION / "key.csv", ANNOTATION / "judge.csv"
    if not (key.exists() and judge.exists()):
        return None
    k = pd.read_csv(key)
    j = pd.read_csv(judge, dtype=str)
    return k.merge(j[["uid", "judge", "reason", "model"]], on="uid", how="inner")


@st.cache_data
def evidence() -> dict:
    data = yaml.safe_load(EVIDENCE.read_text())
    return {
        "version": data.get("version"),
        "statements": {s["id"]: s for s in data["statements"]},
        "sources": data.get("sources", {}),
    }


@st.cache_data
def class_distribution() -> pd.DataFrame | None:
    return pd.read_csv(CLASS_DISTRIBUTION) if CLASS_DISTRIBUTION.exists() else None


@st.cache_data
def demo_cases() -> list[dict]:
    data = json_file(str(DEMO_CASES)) or {}
    return data.get("cases", [])


@st.cache_resource
def _image_index() -> dict[str, str]:
    """Image ID -> path under data/raw. Empty if the images are not on this machine."""
    if not RAW_IMAGES.is_dir():
        return {}
    return {p.stem: str(p) for p in RAW_IMAGES.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}


def image_path(image_id: str) -> str | None:
    return _image_index().get(image_id)


def demo_asset(image_id: str, kind: str = "gradcam") -> str | None:
    path = DEMO_ASSETS / f"{image_id}_{kind}.png"
    return str(path) if path.exists() else None


def case_facts(pkg: dict) -> dict:
    """The flattened facts the generator saw (same function as the pipeline)."""
    from src.agent.explainer import case_facts as _facts

    return _facts(pkg)


def system_facts() -> tuple[dict, str]:
    from src.agent.explainer import REFERRAL_POLICY, SYSTEM_FACTS

    return SYSTEM_FACTS, REFERRAL_POLICY
