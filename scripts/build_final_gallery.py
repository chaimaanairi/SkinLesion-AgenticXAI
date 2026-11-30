"""Embed all development images with the final models (retrieval gallery).

The out-of-fold galleries (experiments/retrieval/oof/gallery_fold{k}.npz) serve
development images analysed with fold models. Images analysed with the final
models (uploads, and the Stage 5 test cases) need a gallery embedded with the
same final models. It contains development images only; no test image is read.

Embeddings are the pre-logit features of each member, L2-normalised, as in
src/agent/case_package.py. Progress is saved every CHECKPOINT images, so an
interrupted run continues where it stopped.

Run:
    python -m scripts.build_final_gallery --device mps
Output: experiments/retrieval/final/gallery_final.npz (ignored by Git)
"""

import argparse
import json

import numpy as np
from PIL import Image

from src import config
from src.agent.case_package import CaseBuilder
from src.data.datasets import build_image_index
from src.explainability.gradcam import FROZEN_ENSEMBLE
from src.explainability.gradcam_oof import oof_tables

OUT = config.ROOT / "experiments" / "retrieval" / "final"
GALLERY = OUT / "gallery_final.npz"
PARTIAL = OUT / "gallery_final_partial.npz"
CHECKPOINT = 500


def save(path, ids, feats):
    np.savez(path, image_ids=np.array(ids),
             **{m: np.stack(v).astype(np.float16) for m, v in feats.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description="Final-model retrieval gallery.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if GALLERY.exists():
        raise FileExistsError(f"{GALLERY} exists; delete it to rebuild.")

    members = json.loads(FROZEN_ENSEMBLE.read_text())["ensemble"]["members"]
    dev_ids = [str(i) for i in oof_tables(members)[members[0]].sort_index().index]
    builder = CaseBuilder(fold=None, device=args.device, load_gallery=False)
    index = build_image_index()

    ids, feats = [], {m: [] for m in builder.members}
    if PARTIAL.exists():
        data = np.load(PARTIAL)
        ids = [str(i) for i in data["image_ids"]]
        feats = {m: list(data[m].astype(np.float32)) for m in builder.members}
        print(f"Resuming after {len(ids)} images")
    done = set(ids)

    todo = [i for i in dev_ids if i not in done]
    print(f"Development images: {len(dev_ids)} | to embed: {len(todo)}")
    for n, image_id in enumerate(todo, start=1):
        with Image.open(index[image_id]) as im:
            emb = builder.embed(im.convert("RGB"))
        ids.append(image_id)
        for m in builder.members:
            feats[m].append(emb[m])
        if n % CHECKPOINT == 0:
            save(PARTIAL, ids, feats)
            print(f"  {len(ids)}/{len(dev_ids)}")

    save(GALLERY, ids, feats)
    PARTIAL.unlink(missing_ok=True)
    print(f"Wrote {GALLERY.relative_to(config.ROOT)} ({len(ids)} images)")


if __name__ == "__main__":
    main()
