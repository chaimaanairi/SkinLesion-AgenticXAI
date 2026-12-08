"""Case inspector for the skin lesion agent (Stage 4, research prototype).

Shows, for one image, everything the explanation generator will receive: the
frozen ensemble's decision, the members' votes, the referral rules, the Grad-CAM
maps, similar development cases and the relevant evidence statements.

Development images are analysed with the out-of-fold models that never saw
them. Uploaded images use the final models. Do not use HAM10000 or ISIC 2018
test images: they are reserved for the one-time Stage 5 evaluation.

Run from the project root:
    streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.agent.agent import rejected_claims, run_full_agent
from src.agent.case_package import NAMES, CaseBuilder
from src.agent.checks import check
from src.agent.explainer import Generator, sha
from src.agent.verifier import VERIFIER_VERSION, Verifier
from src.data.datasets import build_image_index
from src.data.training_utils import CLASSES
from src.explainability.gradcam import FROZEN_ENSEMBLE
from src.explainability.gradcam_oof import oof_tables

st.set_page_config(page_title="Skin Lesion Agent Inspector", layout="wide")


@st.cache_resource(max_entries=1, show_spinner="Loading the five ensemble models ...")
def get_builder(fold, device):
    return CaseBuilder(fold=fold, device=device)


@st.cache_resource
def get_generator():
    return Generator()


@st.cache_resource(show_spinner="Loading the NLI verifier (DeBERTa-v3-large) ...")
def get_verifier():
    return Verifier(device="cpu")


@st.cache_resource
def get_index():
    return build_image_index()


@st.cache_data
def development_table() -> pd.DataFrame:
    members = json.loads(FROZEN_ENSEMBLE.read_text())["ensemble"]["members"]
    table = oof_tables(members)[members[0]][["fold", "true"]].copy()
    return table.sort_index()


def gradcam_figure(image, maps, package):
    rgb = np.asarray(image.convert("RGB"))
    panels = [("ensemble", maps["ensemble"])] + list(maps["members"].items())
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3))
    for ax, (name, heat) in zip(axes, panels, strict=True):
        ax.imshow(rgb)
        ax.imshow(np.ma.masked_invalid(heat), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        vote = "" if name == "ensemble" else f" ({package['member_votes'][name]})"
        ax.set_title(f"{name}{vote}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    return fig


def show(image, package, maps, builder, true_label=None):
    index = get_index()
    left, right = st.columns([1, 2])
    with left:
        caption = f"True diagnosis: {true_label}" if true_label else "Uploaded image"
        st.image(image, caption=caption, use_container_width=True)
    with right:
        d = package["decision"]
        st.subheader(f"Decision: {d['name']} ({d['class']})")
        c1, c2, c3 = st.columns(3)
        c1.metric("Confidence", f"{package['confidence']:.2f}")
        c2.metric("Members agreeing", f"{package['votes_for_decision']} / 5")
        c3.metric("Decision rule", d["rule"])
        if true_label:
            ok = true_label == d["class"]
            (st.success if ok else st.warning)(
                "Correct" if ok else f"Wrong: true diagnosis is {NAMES[true_label]}"
            )
        fired = [r for r in package["referral"]["rules"] if r["fired"]]
        if fired:
            st.error(
                "Recommendation: REFER\n\n"
                + "\n\n".join(f"**{r['rule']}**: {r['reason']}" for r in fired)
            )
        else:
            st.info("Recommendation: no referral rule fired")
        st.bar_chart(pd.Series(package["probabilities"], name="probability"))

    st.markdown("#### Member votes")
    st.dataframe(
        pd.DataFrame(
            {
                m: {c: round(float(p), 3) for c, p in zip(CLASSES, probs, strict=True)}
                for m, probs in maps["member_probs"].items()
            }
        ).T.assign(vote=pd.Series(package["member_votes"])),
        use_container_width=True,
    )

    st.markdown(f"#### Grad-CAM for '{package['gradcam']['explained_class']}'")
    st.caption(
        f"Peak region: {package['gradcam']['peak_region']} · share of map in its top "
        f"10% of pixels: {package['gradcam']['top10_mass']:.2f} · share at the "
        f"image border: {package['gradcam']['border_mass']:.2f}"
    )
    st.pyplot(gradcam_figure(image, maps, package))

    st.markdown("#### Similar confirmed cases (development set, lesion-disjoint)")
    if package["similar_cases"]:
        cols = st.columns(len(package["similar_cases"]))
        for col, case in zip(cols, package["similar_cases"], strict=True):
            with Image.open(index[case["image_id"]]) as im:
                col.image(im.convert("RGB"), use_container_width=True)
            col.caption(f"{case['diagnosis']} · similarity {case['similarity']:.2f}")
    else:
        st.caption("Not available for uploaded images.")

    st.markdown("#### Evidence statements available to the agent")
    statements = {s["id"]: s for s in builder.evidence["statements"]}
    sources = builder.evidence["sources"]
    for sid in package["evidence_ids"]:
        s = statements[sid]
        with st.expander(f"{sid} · {s['type']} · {s['diagnosis']}"):
            st.write(s["text"])
            st.caption(f"Source: {sources[s['source']]['citation']}")

    explanation_panel(package)

    with st.expander("Case package"):
        st.json(package)


def explanation_panel(package):
    generator = get_generator()
    s = generator.settings
    st.markdown("#### Explanation (LLM)")
    st.caption(
        f"Model {s['model']} · prompt {s['prompt']} · evidence "
        f"{generator.evidence['version']}. The LLM receives the case facts and "
        "evidence below, never the image."
    )
    with st.expander("Exact request sent to the LLM"):
        st.json(generator.request(package))
    key = "explanation_" + sha(json.dumps(package, sort_keys=True)) + s["prompt"]
    if st.button("Generate explanation"):
        with st.spinner(f"Calling {s['model']} ..."):
            st.session_state[key] = generator.generate(package, source="app")
    record = st.session_state.get(key)
    if record is None:
        return
    if record.get("error"):
        st.error(record["error"])
        return
    out = record["output"]
    result = check(out, package, generator.statements)
    agent = st.session_state.get(key + "_b4")
    verdict = {}
    if agent:
        verdict = {r["claim"]: r for r in agent["rows_round0"]}
        rejected0 = {r["claim"]: r["reasons"] for r in agent["rejected_round0"]}
    st.markdown("##### Draft explanation" if agent else "")
    st.write(f"**{out['summary']}**")
    for i, c in enumerate(out["claims"], start=1):
        cites = ", ".join([f"`{k}`" for k in c["case_fields"]] + c["evidence_ids"])
        badge = ""
        if agent:
            if i in rejected0:
                badge = "❌ rejected: " + "; ".join(rejected0[i]) + " · "
            else:
                e = verdict.get(i, {}).get("entailment")
                badge = "✅ supported" + (f" (entailment {e:.2f})" if e is not None else "") + " · "
        st.markdown(f"{i}. {c['text']}  \n<small>{badge}{c['kind']} · {cites}</small>",
                    unsafe_allow_html=True)
    st.write(f"*Uncertainty:* {out['uncertainty']}")
    st.write(f"*Recommendation:* {out['recommendation']}")
    if result["passed"]:
        st.success("Deterministic checks passed")
    else:
        st.error("Deterministic checks failed: " + json.dumps(result["errors"]))
    if result["warnings"]:
        st.warning("Warnings for review: " + json.dumps(result["warnings"]))
    t = record["tokens"]
    st.caption(
        f"Returned model {record.get('model_returned')} · tokens in {t['input']}, "
        f"out {t['output']}, thinking {t['thinking']} · {record['latency_s']} s · "
        "logged to experiments/agent/generator_log.jsonl"
    )
    full_agent_panel(record, package, generator, key)


def full_agent_panel(record, package, generator, key):
    """Full agent (B4): verify the draft, repair once, remove what still fails."""
    st.markdown("#### Full agent (B4): verify, repair, remove")
    st.caption(
        f"Each claim is checked against its cited sources by a local NLI model "
        f"({VERIFIER_VERSION}, threshold 0.5). Rejected claims go back to the LLM once "
        "for repair; claims still rejected are removed. In the thesis evaluation this "
        "verifier missed most added interpretations, so a ✅ is not a guarantee."
    )
    if st.button("Verify and repair (full agent)"):
        verifier = get_verifier()
        with st.spinner("Verifying the draft and repairing if needed ..."):
            rejected, rows, _ = rejected_claims(
                record["output"], package, generator.statements, verifier)
            agent = run_full_agent(record, package, generator, verifier, source="app")
            agent["rows_round0"] = rows
            agent["rejected_round0"] = rejected
            st.session_state[key + "_b4"] = agent
            st.rerun()
    agent = st.session_state.get(key + "_b4")
    if agent is None:
        return
    if agent.get("error"):
        st.error("Repair call failed: " + str(agent["error"]))
        return
    n_rej = len(agent["rejected_round0"])
    if agent["rounds"] == 0:
        st.success("All draft claims passed the checks and the verifier; no repair needed.")
    else:
        st.warning(f"{n_rej} draft claim(s) rejected (marked ❌ above); one repair round run.")
    final = agent["final"]
    st.markdown("##### Final explanation")
    st.write(f"**{final['summary']}**")
    for i, c in enumerate(final["claims"], start=1):
        cites = ", ".join([f"`{k}`" for k in c["case_fields"]] + c["evidence_ids"])
        st.markdown(f"{i}. {c['text']}  \n<small>{c['kind']} · {cites}</small>",
                    unsafe_allow_html=True)
    st.write(f"*Uncertainty:* {final['uncertainty']}")
    st.write(f"*Recommendation (set by the referral policy):* {final['recommendation']}")
    if agent["removed"]:
        with st.expander(f"Removed after repair ({len(agent['removed'])})"):
            for r in agent["removed"]:
                st.markdown(f"- ~~{r['text']}~~  \n<small>{'; '.join(r['reasons'])}</small>",
                            unsafe_allow_html=True)
    rep_rec = agent.get("repair_record")
    if rep_rec and rep_rec.get("tokens"):
        t = rep_rec["tokens"]
        st.caption(f"Repair call: tokens in {t['input']}, out {t['output']} · "
                   f"{rep_rec.get('latency_s')} s")


st.title("Skin lesion agent: case inspector")
st.caption(
    "Research prototype, not for clinical use. The explanation is checked "
    "deterministically and by an independent NLI verifier; the full agent repairs "
    "or removes claims the verifier rejects."
)

with st.sidebar:
    mode = st.radio(
        "Image source", ["Development image (out-of-fold)", "Upload an image"]
    )
    device = st.selectbox("Device", ["mps", "cpu"])

if mode.startswith("Development"):
    table = development_table()
    with st.sidebar:
        classes = st.multiselect("True diagnosis", CLASSES, default=CLASSES)
        ids = table.index[table["true"].isin(classes)].tolist()
        if st.button("Random image") and ids:
            st.session_state["image_id"] = str(np.random.default_rng().choice(ids))
        current = st.session_state.get("image_id", ids[0] if ids else None)
        image_id = st.selectbox(
            "Image", ids, index=ids.index(current) if current in ids else 0
        )
    if image_id:
        fold = int(table.loc[image_id, "fold"])
        builder = get_builder(fold, device)
        with Image.open(get_index()[image_id]) as im:
            image = im.convert("RGB")
        with st.spinner(f"Analysing {image_id} with the fold-{fold} models ..."):
            package, maps = builder.build(image, image_id=image_id)
        show(image, package, maps, builder, true_label=table.loc[image_id, "true"])
else:
    st.warning(
        "The models were trained on dermoscopic images only: predictions on ordinary "
        "clinical or phone photos are not reliable. Uploaded images use the final models. Do not upload HAM10000 or ISIC 2018 "
        "test images; development images belong in the other mode."
    )
    upload = st.file_uploader("Dermoscopic image", type=["jpg", "jpeg", "png"])
    if upload:
        builder = get_builder(None, device)
        image = Image.open(upload).convert("RGB")
        with st.spinner("Analysing with the final models ..."):
            package, maps = builder.build(image, image_id=upload.name)
        show(image, package, maps, builder)
