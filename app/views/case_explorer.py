"""Case Explorer: the live pipeline on one image.

Development images are analysed with the out-of-fold models that never saw
them; uploaded images use the final models. HAM10000 and ISIC 2018 test images
must not be uploaded here (they belong to the frozen evaluation).
"""

import json

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from app.ui import artifacts as A
from app.ui import components as C
from app.ui.theme import CLASSES, MEMBER_NAMES, callout, footer, hero, pill, raw, section


# ---------- live resources (loaded lazily, cached) ----------

@st.cache_resource(max_entries=1, show_spinner="Loading the five ensemble models ...")
def get_builder(fold, device):
    from src.agent.case_package import CaseBuilder
    return CaseBuilder(fold=fold, device=device)


@st.cache_resource
def get_generator():
    from src.agent.explainer import Generator
    return Generator()


@st.cache_resource(show_spinner="Loading the NLI verifier (DeBERTa-v3-large) ...")
def get_verifier():
    from src.agent.verifier import Verifier
    return Verifier(device="cpu")


@st.cache_resource
def get_index():
    from src.data.datasets import build_image_index
    return build_image_index()


@st.cache_data
def development_table() -> pd.DataFrame:
    from src.explainability.gradcam import FROZEN_ENSEMBLE
    from src.explainability.gradcam_oof import oof_tables
    members = json.loads(FROZEN_ENSEMBLE.read_text())["ensemble"]["members"]
    return oof_tables(members)[members[0]][["fold", "true"]].copy().sort_index()


def gradcam_figure(image, maps, package):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rgb = np.asarray(image.convert("RGB"))
    panels = [("Ensemble", maps["ensemble"])] + [(MEMBER_NAMES.get(m, m), h) for m, h in maps["members"].items()]
    votes = {MEMBER_NAMES.get(m, m): v for m, v in package["member_votes"].items()}
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.2), facecolor="#F7F3EA")
    for ax, (name, heat) in zip(axes, panels, strict=True):
        ax.imshow(rgb)
        ax.imshow(np.ma.masked_invalid(heat), cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        title = name if name == "Ensemble" else f"{name} · {votes.get(name, '')}"
        ax.set_title(title, fontsize=10, color="#1F2430")
        ax.axis("off")
    fig.tight_layout()
    return fig


# ---------- page ----------

hero("Interactive case explorer", "One image, <span>end to end</span>",
     "The live pipeline: five models, referral rules, Grad-CAM, similar cases, and an explanation you can "
     "generate, verify and repair. Model loading takes a moment the first time.")

with st.sidebar:
    st.markdown("#### Case source")
    mode = st.radio("Image source", ["Development image (out-of-fold)", "Upload a dermoscopic image"],
                    label_visibility="collapsed")
    device = st.selectbox("Device", ["mps", "cpu"], help="mps uses the Apple GPU.")

package = maps = image = builder = None
true_label = None
try:
    if mode.startswith("Development"):
        table = development_table()
        with st.sidebar:
            classes = st.multiselect("Dataset label", CLASSES, default=CLASSES)
            ids = table.index[table["true"].isin(classes)].tolist()
            if st.button("Random image", use_container_width=True) and ids:
                st.session_state["ce_image_id"] = str(np.random.default_rng().choice(ids))
            current = st.session_state.get("ce_image_id", ids[0] if ids else None)
            image_id = st.selectbox("Image", ids, index=ids.index(current) if current in ids else 0)
        if image_id:
            fold = int(table.loc[image_id, "fold"])
            builder = get_builder(fold, device)
            with Image.open(get_index()[image_id]) as im:
                image = im.convert("RGB")
            with st.spinner(f"Analysing {image_id} with the fold-{fold} models ..."):
                package, maps = builder.build(image, image_id=image_id)
            true_label = table.loc[image_id, "true"]
    else:
        callout("The models were trained on dermoscopic images only; predictions on ordinary clinical or phone "
                "photos are not reliable. Uploaded images use the final models. Do not upload HAM10000 or "
                "ISIC 2018 test images: they belong to the frozen evaluation.")
        upload = st.file_uploader("Dermoscopic image", type=["jpg", "jpeg", "png"])
        if upload:
            builder = get_builder(None, device)
            image = Image.open(upload).convert("RGB")
            with st.spinner("Analysing with the final models ..."):
                package, maps = builder.build(image, image_id=upload.name)
except Exception as exc:  # live models or data missing on this machine
    st.error(f"The live pipeline is not available here: {type(exc).__name__}: {exc}")
    st.info("All other pages work from saved research artifacts. The Presentation needs neither the models nor the API.")
    footer()
    st.stop()

if package is None:
    st.info("Choose an image in the sidebar.")
    footer()
    st.stop()

# 01 image + decision
section("Image and prediction", "What the classifiers saw, and what the ensemble decided.", "01")
left, right = st.columns([1, 1.35])
with left:
    st.image(image, caption="Dataset image (out-of-fold)" if true_label else "Uploaded image",
             use_container_width=True)
with right:
    C.decision_header(package, true_label)
    C.probability_chart(package["probabilities"], package["decision"]["class"])

# 02 ensemble
section("Ensemble intelligence", "Each member votes for its top class; the decision comes from the averaged, "
        "calibrated probabilities, so a minority can win when the majority is unsure.", "02")
C.votes_strip(package["member_votes"], package["decision"]["class"])
with st.expander("Member probabilities"):
    st.dataframe(pd.DataFrame({MEMBER_NAMES.get(m, m): {c: round(float(p), 3) for c, p in zip(CLASSES, probs)}
                               for m, probs in maps["member_probs"].items()}).T, use_container_width=True)

# 03 referral
section("Risk-sensitive referral", "A classification is a prediction. A referral is a separate, rule-based "
        "recommendation computed from it.", "03")
C.referral_pathway(package)

# 04 grad-cam
section("Where the models focus", "Grad-CAM maps for the explained class, for the ensemble and each member.", "04")
C.gradcam_summary(package["gradcam"])
st.pyplot(gradcam_figure(image, maps, package))

# 05 similar
section("Similar development cases", "Context from the five nearest images in the development gallery.", "05")
try:
    index = get_index()
except Exception:
    index = {}
sims = package.get("similar_cases") or []
if sims:
    cols = st.columns(len(sims))
    for col, s in zip(cols, sims):
        with col:
            if s["image_id"] in index:
                with Image.open(index[s["image_id"]]) as im:
                    st.image(im.convert("RGB"), use_container_width=True)
            raw(f'<div class="sx-note">dataset label <b>{s["diagnosis"]}</b> · similarity {s["similarity"]:.3f}</div>')
    raw('<div class="sx-note" style="margin-top:8px">Nearest by cosine similarity of model features, from a '
        'lesion-disjoint gallery. Context, not proof of the diagnosis.</div>')
else:
    st.caption("No similar cases for uploaded images (no gallery for the final models).")

# 06 agentic explanation
section("Agentic explanation", "The language model receives the case facts below and the offered evidence, never "
        "the image. Generating calls the Anthropic API (a few cents per case).", "06")
C.method_legend()

try:
    generator = get_generator()
except Exception as exc:
    st.warning(f"Explanation generator unavailable: {exc}")
    footer()
    st.stop()

from src.agent.agent import rejected_claims, run_full_agent  # noqa: E402
from src.agent.checks import check  # noqa: E402
from src.agent.explainer import sha  # noqa: E402

s = generator.settings
with st.expander("Case facts and the exact request sent to the LLM"):
    st.json(generator.request(package))
with st.expander(f"Evidence offered for this case ({len(package['evidence_ids'])} statements)"):
    ev = A.evidence()
    for sid in package["evidence_ids"]:
        st.markdown(f"**{sid}** · {ev['statements'][sid]['text']}")

key = "ce_expl_" + sha(json.dumps(package, sort_keys=True)) + s["prompt"]
b1, b2, _ = st.columns([1, 1, 2])
if b1.button("Generate explanation", type="primary", use_container_width=True):
    with st.spinner(f"Calling {s['model']} ..."):
        st.session_state[key] = generator.generate(package, source="app")
        st.session_state.pop(key + "_b4", None)
record = st.session_state.get(key)
if record and not record.get("error"):
    if b2.button("Verify and repair (B4)", use_container_width=True):
        verifier = get_verifier()
        with st.spinner("Verifying claims and repairing if needed ..."):
            rej, rows, _ = rejected_claims(record["output"], package, generator.statements, verifier)
            agent = run_full_agent(record, package, generator, verifier, source="app")
            agent["rows_round0"] = rows
            st.session_state[key + "_b4"] = agent

if record is None:
    st.caption(f"Model {s['model']} · prompt {s['prompt']} · evidence {generator.evidence['version']}")
elif record.get("error"):
    st.error(record["error"])
else:
    out = record["output"]
    result = check(out, package, generator.statements)
    agent = st.session_state.get(key + "_b4")
    verdict = {r["claim"]: r for r in (agent or {}).get("rows_round0", [])}
    rejected0 = {r["claim"]: r["reasons"] for r in (agent or {}).get("rejected_round0", [])}

    draft, final_col = st.columns(2) if agent and not agent.get("error") else (st.container(), None)
    with draft:
        st.markdown("##### Draft" if agent else "##### Explanation")
        raw(f"<p><b>{out['summary']}</b></p>")
        for i, c in enumerate(out["claims"], 1):
            badges, state = [], ""
            if agent:
                if i in rejected0:
                    badges.append(pill("rejected: " + "; ".join(rejected0[i]), "red"))
                    state = "rej"
                else:
                    e = verdict.get(i, {}).get("entailment")
                    badges.append(pill(f"NLI supported {e:.2f}" if e is not None else "NLI supported", "teal"))
                    state = "ok"
            C.claim_card(c["text"], c, badges, state, i)
        raw(f'<div class="sx-note"><i>Uncertainty:</i> {out["uncertainty"]}</div>')
        (st.success if result["passed"] else st.error)(
            "Deterministic checks passed" if result["passed"] else "Checks failed: " + json.dumps(result["errors"]))
        if result["warnings"]:
            st.warning("Warnings for review: " + json.dumps(result["warnings"]))
    if final_col is not None:
        with final_col:
            final = agent["final"]
            st.markdown("##### Final (B4)")
            raw(f"<p><b>{final['summary']}</b></p>")
            for i, c in enumerate(final["claims"], 1):
                C.claim_card(c["text"], c, [pill("kept", "teal")], "ok", i)
            for r in agent["removed"]:
                C.claim_card(r["text"], None, [pill("removed: " + "; ".join(r["reasons"]), "red")], "removed")
            raw(f'<div class="sx-note">Recommendation set by the referral policy: <b>{final["recommendation"]}</b>. '
                f'Repair rounds: {agent["rounds"]}.</div>')
    elif agent and agent.get("error"):
        st.error("Repair call failed: " + str(agent["error"]))
    with st.expander("Evidence trace: what each claim cites"):
        C.evidence_trace((agent or {}).get("final", out)["claims"] if agent and not agent.get("error")
                         else out["claims"], package)
    t = record["tokens"]
    st.caption(f"{record.get('model_returned')} · tokens in {t['input']}, out {t['output']} · "
               f"{record['latency_s']} s · logged to experiments/agent/generator_log.jsonl")
    callout("A green NLI badge is not a guarantee: in the Stage 5 evaluation the verifier caught only about one "
            "in ten claims the LLM judge found not fully supported (see Research Results).")

footer()
