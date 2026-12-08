"""Research Results: measured findings, read from the frozen analysis files."""

import altair as alt
import pandas as pd
import streamlit as st

from app.ui import artifacts as A
from app.ui import charts
from app.ui.components import _chart_theme
from app.ui.theme import MEMBER_NAMES, TEAL, callout, cards, footer, hero, pct, raw, section

hero("Research results", "What the experiments <span>measured</span>",
     "Every number on this page is read from the saved evaluation files in the repository. Each result is shown "
     "with its dataset, its sampling and its uncertainty.")

# ---------------- model selection ----------------
section("Model selection: 7 → 5 → 1", "Seven architectures were trained under one identical protocol. The ensemble "
        "members were chosen on development data only (5-fold cross-validation), before the test set was used.", "1")
members_cfg = A.json_file(str(A.FROZEN_MEMBERS))
ens_cfg = A.json_file(str(A.FROZEN_ENSEMBLE))
if members_cfg and ens_cfg:
    chosen = ens_cfg["ensemble"]["members"]
    sel = ens_cfg["selection"]
    cards([
        {"label": "Evaluated models", "value": str(len(members_cfg["models"])),
         "note": "CNNs and transformers, same folds, epochs rule, seed and class weights."},
        {"label": "Selected models", "value": str(len(chosen)),
         "note": "Best subset by cross-validated macro-F1; when scores are within 0.005, fewer models win."},
        {"label": "Final ensemble", "value": "1",
         "note": f"Equal-weight average, calibrated. Development macro-F1 {sel['crossfit_oof_macro_f1']:.3f}, "
                 f"+{sel['vs_best_single_oof']['difference']:.3f} over the best single model.", "tone": "accent"},
    ], columns=3)
    rows = []
    for m, v in members_cfg["models"].items():
        mean, sd = [float(x) for x in v["cv_macro_f1"].replace("±", " ").split()]
        rows.append({"model": MEMBER_NAMES.get(m, m), "cv": mean, "sd": sd,
                     "status": "In the ensemble" if m in chosen else "Not selected"})
    df = pd.DataFrame(rows).sort_values("cv", ascending=False)
    order = list(df["model"])
    df["label"] = [f"{c:.3f} ± {s:.3f}" for c, s in zip(df["cv"], df["sd"])]
    ch = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("model:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)),
        x=alt.X("cv:Q", title="Macro-F1, 5-fold cross-validation (development data)", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("status:N", scale=alt.Scale(domain=["In the ensemble", "Not selected"], range=[TEAL, "#D9D0BE"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["model", "status", alt.Tooltip("label:N", title="CV macro-F1")])
    txt = ch.mark_text(align="left", dx=6).encode(text="label:N", color=alt.value("#1F2430"))
    left, right = st.columns([1.7, 1])
    with left:
        st.altair_chart(_chart_theme((ch + txt).properties(height=alt.Step(38), title="Seven candidates")),
                        use_container_width=True)
    with right:
        gain = sel["vs_best_single_oof"]
        ens_f1 = sel["crossfit_oof_macro_f1"]
        best_name = df.iloc[0]["model"]
        cmp = pd.DataFrame([
            {"model": f"Best single ({best_name})", "f1": ens_f1 - gain["difference"], "kind": "Single"},
            {"model": "Ensemble of 5", "f1": ens_f1, "kind": "Ensemble"},
        ])
        bars = alt.Chart(cmp).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("model:N", sort=list(cmp["model"]), title=None, axis=alt.Axis(labelAngle=0, labelLimit=200)),
            y=alt.Y("f1:Q", title="Macro-F1, development data", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["Ensemble", "Single"], range=[TEAL, "#B9AE99"]),
                            legend=None),
            tooltip=["model", alt.Tooltip("f1:Q", format=".3f")])
        lab = bars.mark_text(dy=-8).encode(text=alt.Text("f1:Q", format=".3f"), color=alt.value("#1F2430"))
        st.altair_chart(_chart_theme((bars + lab).properties(height=330, title="Why one ensemble")),
                        use_container_width=True)
        raw(f'<div class="sx-note">Gain +{gain["difference"]:.3f}, 95% CI {gain["ci95"][0]:+.3f} to '
            f'{gain["ci95"][1]:+.3f}: the interval excludes zero, so the ensemble is reliably better than its best '
            'member.</div>')
    out = [MEMBER_NAMES.get(m, m) for m in members_cfg["models"] if m not in chosen]
    raw(f'<div class="sx-note">Not selected: {", ".join(out)}. They had the lowest cross-validated macro-F1 and '
        'were not part of the best-scoring subset in the fusion study (src/evaluation/fusion_study.py, decision '
        'D-P2-07). The selection rule was fixed before the search was run.</div>')

# ---------------- classifier ----------------
section("Classification: internal held-out test", "Frozen five-model ensemble on the HAM10000 test partition, "
        "split at lesion level so no lesion appears in both training and test data.", "2")
test = A.json_file(str(A.TEST_METRICS))
if test:
    thr, am, ci = test["mel_threshold_decision"], test["argmax"], test.get("bootstrap_95ci", {})

    def rng(key):
        v = ci.get(key)
        return f"95% CI {v[0]:.3f}–{v[1]:.3f}" if v else ""

    cards([
        {"label": "Macro-F1", "value": f"{thr['macro_f1']:.3f}", "note": f"Melanoma-threshold rule. {rng('ensemble_threshold_macro_f1')}", "tone": "accent"},
        {"label": "Balanced accuracy", "value": f"{thr['balanced_accuracy']:.3f}", "note": rng("ensemble_threshold_balanced_accuracy"), "tone": "accent"},
        {"label": "Melanoma recall", "value": pct(thr["melanoma_recall"]), "note": f"{pct(am['melanoma_recall'])} with plain argmax. {rng('ensemble_threshold_melanoma_recall')}", "tone": "accent"},
        {"label": "Macro AUC", "value": f"{am['macro_auc']:.3f}", "note": f"Calibration ECE {test['calibration']['after_ensemble_temperature']['ece']:.3f} after ensemble temperature."},
    ])
    raw(f'<div class="sx-note" style="margin-top:8px">{test["n_test_images"]} test images. '
        f'Partition note from the evaluation file: “{test.get("test_partition_history", "")}”</div>')

    members = test.get("members_argmax", {})
    if members:
        df = pd.DataFrame([{"model": MEMBER_NAMES.get(m, m), "macro_f1": v["macro_f1"]} for m, v in members.items()]
                          + [{"model": "Ensemble (threshold)", "macro_f1": thr["macro_f1"]}])
        df["kind"] = ["Ensemble" if "Ensemble" in m else "Member" for m in df["model"]]
        df = df.sort_values("macro_f1", ascending=False)
        order = list(df["model"])
        ch = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("model:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)), x=alt.X("macro_f1:Q", title="Macro-F1 (test)", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["Ensemble", "Member"], range=[TEAL, "#B9AE99"]), legend=None),
            tooltip=["model", alt.Tooltip("macro_f1:Q", format=".3f")])
        txt = ch.mark_text(align="left", dx=6, color="#1F2430").encode(text=alt.Text("macro_f1:Q", format=".3f"))
        st.altair_chart(_chart_theme((ch + txt).properties(height=alt.Step(40), title="Ensemble vs members")), use_container_width=True)

ext = A.json_file(str(A.EXTERNAL))
section("Classification: external test (ISIC 2018)", "Same frozen ensemble, no parameter fitted on ISIC 2018; "
        "a check of ISIC Archive lesion IDs found no ISIC 2018 test lesion in HAM10000.", "3")
if ext:
    p = ext["primary"]
    e = p["ensemble"]
    cards([
        {"label": "Macro-F1", "value": f"{e['thr_macro_f1']:.3f}", "note": "Melanoma-threshold rule.", "tone": "accent"},
        {"label": "Balanced accuracy", "value": f"{e['thr_balanced_accuracy']:.3f}", "tone": "accent"},
        {"label": "Melanoma recall", "value": pct(e["thr_mel_recall"]), "note": f"{pct(e['mel_recall'])} with plain argmax.", "tone": "accent"},
        {"label": "Macro AUC", "value": f"{e['macro_auc']:.3f}", "note": f"ECE {e['ece']:.3f}."},
    ])
    raw(f'<div class="sx-note" style="margin-top:8px">{p["n_images"]} images from {p["n_lesions"]} lesions.</div>')

# ---------------- stage 5 automatic ----------------
section("Explanation study: automatic measures", "200 test lesions (one image each; malignant and rare classes "
        "over-represented), four systems, 800 explanations, all generated by Claude Sonnet 5.5.", "4")
t1 = A.analysis_table("t1_systems.csv")
if t1 is not None:
    t = t1.copy()
    t["system"] = t["system"].str.upper()
    st.dataframe(t.rename(columns={
        "system": "System", "explanations": "Explanations", "claims": "Claims",
        "claims_per_explanation": "Claims / explanation", "claims_with_check_error": "Claims with check error",
        "verifier_supported_rate": "NLI-supported rate", "explanations_all_supported": "Explanations fully NLI-supported",
        "recommendation_correct": "Recommendation matches policy"}), hide_index=True, use_container_width=True)
t2 = A.analysis_table("t2_full_agent.csv")
if t2 is not None:
    r = t2.iloc[0]
    raw(f'<div class="sx-note">B4 on 200 cases: {int(r["repaired"])} cases needed a repair round, '
        f'{int(r["claims_rejected_in_draft"])} draft claims were rejected, {int(r["claims_removed_after_repair"])} '
        f'claims were removed after repair, {int(r["recommendation_corrected"])} recommendations needed correction.</div>')
callout("B4 reaches 1.000 on the NLI-supported rate because it removes what the verifier rejects. That number "
        "describes the mechanism, not the truth of the claims.")

# ---------------- stage 5 judge ----------------
section("Explanation study: LLM-judge evaluation", "A stratified sample of 150 claims, labelled S / P / U by an LLM "
        "judge (Claude Opus 5.5) using the same sources a human annotator would see. Rates are weighted to all "
        "claims; intervals are 95% bootstrap intervals within strata.", "5")
t7 = A.analysis_table("t7_judge.csv")
t10 = A.analysis_table("t10_judge_differences.csv")
c1, c2 = st.columns(2)
if t7 is not None:
    with c1:
        charts.judge_rates(t7)
if t10 is not None:
    with c2:
        excl = charts.judge_differences(t10)
    raw(f'<div class="sx-note">Green: interval excludes zero. Ochre: interval contains zero ({", ".join(excl)}), '
        'so these improvements are not established at this sample size.</div>')
if t7 is not None:
    s = t7.set_index("system")
    raw(f'<div class="sx-note" style="margin-top:6px">Unsupported (U) share: B1 {pct(s.loc["b1","unsupported"])}, '
        f'B2–B4 {pct(s.loc["b2","unsupported"])}. Remaining non-supported claims in B2–B4 are partly supported (P): '
        'a correct core with an added word or interpretation.</div>')

t8 = A.analysis_table("t8_judge.csv")
if t8 is not None:
    r = t8.iloc[0]
    section("The NLI verifier against the judge", f"{int(r['labelled'])} sampled claims from B2–B4. Positive class: "
            "claim not supported (P or U).", "6")
    cards([
        {"label": "Precision of rejections", "value": pct(r["precision_rejects"]),
         "note": "Of the claims the verifier rejects, the share the judge also finds not supported.", "tone": "warn"},
        {"label": "Recall of not-supported claims", "value": pct(r["recall_unsupported"]),
         "note": "Of the claims the judge finds not supported, the share the verifier rejects.", "tone": "warn"},
    ], columns=2)
    callout("Verifier and judge agree poorly. The verifier rejects many correct sentences (often over number "
            "formats) and misses added interpretations such as “confirmed diagnosis” or “attention”. This is a "
            "negative result of the study and is reported as such.")

t5 = A.analysis_table("t5_cost.csv")
if t5 is not None:
    section("Cost of the run", "Claude Sonnet 5.5 at $2 / $10 per million input / output tokens.", "7")
    tot = t5[t5["system"] == "total"].iloc[0]
    cards([{"label": "API calls", "value": f"{int(tot['calls'])}"},
           {"label": "Total cost", "value": f"${tot['cost_usd']:.2f}"},
           {"label": "Per explanation", "value": f"${tot['cost_usd'] / 800:.3f}", "note": "Averaged over 800 explanations."}],
          columns=3)

section("How to read these results")
raw("""<div class="sx-note">
• The explanation study used 200 test cases sampled by diagnosis, so it reports explanation quality, not classifier performance.<br>
• Judge labels come from an LLM (Claude Opus 5.5), of the same model family as the generator.<br>
• Judge and generator come from the same model family, which may bias the judge.<br>
• 30–40 judged claims per system: only the B1 → B2 difference is clearly larger than the uncertainty.
</div>""")
footer()
