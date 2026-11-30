"""Out-of-fold similar-case retrieval with the frozen ensemble members (Stage 4).

For fold k, the cross-validation models of the five frozen members trained
without fold k embed
  - the queries: the 300 fold-k images already analysed with Grad-CAM
    (oof_gradcam.csv), and
  - the gallery: all development images of the other four folds, i.e. the images
    those models were trained on.
This mirrors deployment, where the final models (trained on all development
images) search the development set for a new image. Folds are lesion-disjoint,
so a query can never retrieve another image of its own lesion. No test image is
used.

Embedding: each member's pre-logit features (timm forward_head, pre_logits=True),
L2-normalised. Similarity = mean cosine similarity over the five members.

Check: the member's classifier applied to the query embeddings reproduces the
stored out-of-fold predictions (largest absolute difference reported).

Pre-specified analysis (fixed before the run):
  - precision@k (k = 1, 5, 10): share of neighbours with the query's diagnosis,
    overall, per class, and macro-averaged; gallery prevalence = chance level;
  - k-NN diagnosis (top 10, similarity-weighted vote) against the ensemble:
    balanced accuracy, and how often k-NN is right where the ensemble is wrong,
    including the shared errors (all five members wrong);
  - melanoma: share of melanoma neighbours (top 10) as a melanoma score, its
    AUROC for true melanoma, and how many melanomas missed by the ensemble have
    at least 3 melanoma neighbours;
  - error detection: does neighbour support for the predicted class (share of
    top-10 neighbours with that diagnosis) add to confidence and vote
    disagreement? Fold-wise cross-validated logistic regression, as for Grad-CAM.

Gallery embeddings are cached per fold (NPZ, not in Git), so an interrupted run
resumes at the next fold.

Run:
    python -m src.explainability.retrieval_oof --check --device mps
    python -m src.explainability.retrieval_oof --device mps
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from src import config
from src.data.datasets import build_image_index
from src.data.training_utils import CLASSES, get_evaluation_transform
from src.evaluation.calibrate import PROB_COLUMNS
from src.explainability.gradcam import FROZEN_ENSEMBLE
from src.explainability.gradcam_oof import oof_tables
from src.models.factory import create_model

OOF_GRADCAM = (
    config.ROOT / "experiments" / "explainability" / "gradcam_oof" / "oof_gradcam.csv"
)
OUTPUT_DIR = config.ROOT / "experiments" / "retrieval" / "oof"
K_VALUES = (1, 5, 10)
K_VOTE = 10
MEL_NEIGHBOURS = 3
TOP_SAVED = 20
BATCH = 32
CHECK_GALLERY = 200
SEED = 42


class ImageSet(torch.utils.data.Dataset):
    """One image, transformed once per member."""

    def __init__(self, paths, transforms):
        self.paths, self.transforms = paths, transforms

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as image:
            image = image.convert("RGB")
            return tuple(t(image) for t in self.transforms)


def load_fold_models(members, fold, device):
    models = {}
    for name in members:
        path = (
            config.ROOT / "experiments" / "cv" / name / f"fold{fold}" / "best_model.pt"
        )
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("model_name") != name or int(ck.get("fold", -1)) != fold:
            raise RuntimeError(f"{path}: checkpoint does not match {name} fold {fold}")
        if ck.get("classes") != list(CLASSES):
            raise RuntimeError(f"{path}: class order differs")
        model = create_model(name, num_classes=len(CLASSES), pretrained=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        models[name] = model.to(device).eval()
    return models


def embed(models, members, ids, index, device, workers):
    """L2-normalised pre-logit embeddings and raw probabilities per member."""
    transforms = [get_evaluation_transform(m) for m in members]
    loader = torch.utils.data.DataLoader(
        ImageSet([index[i] for i in ids], transforms),
        batch_size=BATCH,
        num_workers=workers,
    )
    embs = {m: [] for m in members}
    probs = {m: [] for m in members}
    with torch.no_grad():
        for batch in loader:
            for name, x in zip(members, batch, strict=True):
                model = models[name]
                feats = model.forward_head(
                    model.forward_features(x.to(device)), pre_logits=True
                )
                logits = model.get_classifier()(feats)
                feats = feats.float().cpu().numpy()
                logits = logits.float().cpu().numpy().astype(np.float64)
                shifted = logits - logits.max(axis=1, keepdims=True)
                p = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
                embs[name].append(feats / np.linalg.norm(feats, axis=1, keepdims=True))
                probs[name].append(p)
    return (
        {m: np.concatenate(v).astype(np.float32) for m, v in embs.items()},
        {m: np.concatenate(v) for m, v in probs.items()},
    )


def similarity(query, gallery, members):
    return np.mean([query[m] @ gallery[m].T for m in members], axis=0)


def per_query(table, neighbours):
    """Per-query retrieval measures from the top neighbours."""
    rows = []
    for qid, group in neighbours.groupby("query_id", sort=False):
        q = table.loc[qid]
        labels = group.sort_values("rank")["neighbour_dx"].to_numpy()
        sims = group.sort_values("rank")["similarity"].to_numpy()
        votes = {c: sims[:K_VOTE][labels[:K_VOTE] == c].sum() for c in CLASSES}
        rows.append(
            {
                "image_id": qid,
                **{
                    f"p_at_{k}": float((labels[:k] == q["true"]).mean())
                    for k in K_VALUES
                },
                "knn_pred": max(votes, key=votes.get),
                "support_pred": float((labels[:K_VOTE] == q["predicted"]).mean()),
                "mel_share": float((labels[:K_VOTE] == "mel").mean()),
                "top1_similarity": float(sims[0]),
            }
        )
    return table.join(pd.DataFrame(rows).set_index("image_id"), how="inner")


def cv_auc(t, cols):
    p = np.zeros(len(t))
    wrong = (~t["correct"]).astype(int).to_numpy()
    for f in sorted(t["fold"].unique()):
        tr, te = (t["fold"] != f).to_numpy(), (t["fold"] == f).to_numpy()
        model = LogisticRegression(max_iter=1000).fit(t.loc[tr, cols], wrong[tr])
        p[te] = model.predict_proba(t.loc[te, cols])[:, 1]
    return float(roc_auc_score(wrong, p))


def summarise(t, prevalence):
    wrong = ~t["correct"]
    shared = wrong & (t["top_votes"] == 5)
    unanimous_ok = t["correct"] & (t["top_votes"] == 5)
    knn_ok = t["knn_pred"] == t["true"]
    mel = t["true"] == "mel"
    missed_mel = mel & (t["predicted"] != "mel")
    per_class = t.groupby("true")[[f"p_at_{k}" for k in K_VALUES]].mean()
    out = {
        "n_queries": len(t),
        "precision_at_k": {f"p_at_{k}": float(t[f"p_at_{k}"].mean()) for k in K_VALUES},
        "macro_precision_at_k": {
            f"p_at_{k}": float(per_class[f"p_at_{k}"].mean()) for k in K_VALUES
        },
        "per_class": {
            c: {
                "n": int((t["true"] == c).sum()),
                "gallery_prevalence": float(prevalence[c]),
                **{k: float(v) for k, v in per_class.loc[c].items()},
            }
            for c in per_class.index
        },
        "knn_vs_ensemble": {
            "ensemble_accuracy": float(t["correct"].mean()),
            "knn_accuracy": float(knn_ok.mean()),
            "ensemble_balanced_accuracy": float(
                balanced_accuracy_score(t["true"], t["predicted"])
            ),
            "knn_balanced_accuracy": float(
                balanced_accuracy_score(t["true"], t["knn_pred"])
            ),
            "ensemble_wrong": int(wrong.sum()),
            "knn_right_where_ensemble_wrong": int((knn_ok & wrong).sum()),
            "knn_wrong_where_ensemble_right": int((~knn_ok & ~wrong).sum()),
            "shared_errors": int(shared.sum()),
            "knn_right_on_shared_errors": int((knn_ok & shared).sum()),
        },
        "support_for_prediction": {
            "correct": float(t.loc[~wrong, "support_pred"].mean()),
            "wrong": float(t.loc[wrong, "support_pred"].mean()),
            "unanimous_correct": float(t.loc[unanimous_ok, "support_pred"].mean()),
            "shared_errors": float(t.loc[shared, "support_pred"].mean()),
        },
        "melanoma": {
            "n_melanoma": int(mel.sum()),
            "auroc_mel_share": float(roc_auc_score(mel, t["mel_share"])),
            "missed_by_ensemble": int(missed_mel.sum()),
            f"missed_with_at_least_{MEL_NEIGHBOURS}_mel_neighbours": int(
                (missed_mel & (t["mel_share"] * K_VOTE >= MEL_NEIGHBOURS)).sum()
            ),
            f"non_mel_with_at_least_{MEL_NEIGHBOURS}_mel_neighbours": int(
                (~mel & (t["mel_share"] * K_VOTE >= MEL_NEIGHBOURS)).sum()
            ),
            "n_non_melanoma": int((~mel).sum()),
        },
    }
    if 0 < wrong.sum() < len(t):
        out["error_detection_auroc"] = {
            "low_support_alone": float(roc_auc_score(wrong, -t["support_pred"])),
            "confidence_plus_votes_cv": cv_auc(t, ["confidence", "top_votes"]),
            "plus_neighbour_support_cv": cv_auc(
                t, ["confidence", "top_votes", "support_pred"]
            ),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Out-of-fold similar-case retrieval.")
    parser.add_argument("--check", action="store_true", help="fold 0, 3 queries")
    parser.add_argument("--device", default="cpu", help="cpu or mps")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if not args.check and (OUTPUT_DIR / "retrieval_summary.json").exists():
        raise FileExistsError(f"{OUTPUT_DIR / 'retrieval_summary.json'} exists.")
    device = torch.device(args.device)

    members = list(json.loads(FROZEN_ENSEMBLE.read_text())["ensemble"]["members"])
    tables = oof_tables(members)
    reference = tables[members[0]]
    queries = pd.read_csv(OOF_GRADCAM).set_index("image_id")
    index = build_image_index()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    folds = [0] if args.check else sorted(queries["fold"].unique())
    neighbour_rows, reproduction = [], []
    for fold in folds:
        q_ids = queries.index[queries["fold"] == fold].tolist()
        g_ids = reference.index[reference["fold"] != fold].tolist()
        if args.check:
            q_ids = q_ids[:3]
            g_ids = list(
                np.random.default_rng(SEED).choice(g_ids, CHECK_GALLERY, False)
            )
        start = time.perf_counter()
        models = load_fold_models(members, fold, device)

        cache = OUTPUT_DIR / f"gallery_fold{fold}.npz"
        if not args.check and cache.exists():
            data = np.load(cache)
            if [str(i) for i in data["image_ids"]] != g_ids:
                raise RuntimeError(f"{cache}: cached gallery differs; delete it")
            gallery = {m: data[m].astype(np.float32) for m in members}
            print(f"fold {fold}: gallery loaded from cache ({len(g_ids)} images)")
        else:
            gallery, _ = embed(models, members, g_ids, index, device, args.workers)
            if not args.check:
                np.savez_compressed(
                    cache,
                    image_ids=np.array(g_ids),
                    **{m: v.astype(np.float16) for m, v in gallery.items()},
                )
            rate = (time.perf_counter() - start) / len(g_ids)
            print(f"fold {fold}: gallery of {len(g_ids)} embedded ({rate:.3f} s/image)")

        query, probs = embed(models, members, q_ids, index, device, args.workers)
        diff = max(
            float(
                np.abs(
                    probs[m] - tables[m].loc[q_ids, PROB_COLUMNS].to_numpy(float)
                ).max()
            )
            for m in members
        )
        reproduction.append(diff)
        sims = similarity(query, gallery, members)
        top = np.argsort(-sims, axis=1)[:, :TOP_SAVED]
        for qi, qid in enumerate(q_ids):
            for rank, gi in enumerate(top[qi], start=1):
                gid = g_ids[gi]
                neighbour_rows.append(
                    {
                        "query_id": qid,
                        "fold": int(fold),
                        "rank": rank,
                        "neighbour_id": gid,
                        "neighbour_dx": reference.loc[gid, "true"],
                        "similarity": float(sims[qi, gi]),
                    }
                )
        print(
            f"fold {fold}: {len(q_ids)} queries done, OOF reproduction error {diff:.1e}, "
            f"{time.perf_counter() - start:.0f} s"
        )
        del models

    neighbours = pd.DataFrame(neighbour_rows)
    table = per_query(queries, neighbours)
    if args.check:
        for qid, row in table.iterrows():
            top3 = neighbours[neighbours["query_id"] == qid].head(3)
            shown = ", ".join(
                f"{r.neighbour_dx} ({r.similarity:.2f})" for r in top3.itertuples()
            )
            print(f"  {qid} ({row['true']} -> {row['predicted']}): {shown}")
        worst = max(reproduction)
        print(f"Max OOF reproduction error: {worst:.1e}")
        print("CHECK OK" if worst < 1e-2 else "CHECK FAILED: OOF not reproduced")
        return

    # Chance level: class share in the development set (each gallery is 4/5 of it).
    prevalence = reference["true"].value_counts(normalize=True).to_dict()
    neighbours.to_csv(OUTPUT_DIR / "neighbours.csv", index=False)
    table.reset_index().to_csv(OUTPUT_DIR / "retrieval.csv", index=False)
    summary = {
        "members": members,
        "embedding": "pre-logit features, L2-normalised, mean cosine over members",
        "k_vote": K_VOTE,
        "max_oof_reproduction_error": float(max(reproduction)),
        **summarise(table, prevalence),
    }
    (OUTPUT_DIR / "retrieval_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
