"""Build the case packages of the 200 Stage 5 test cases (final models).

Reads the image IDs from experiments/agent/stage5/case_ids.txt (no diagnosis),
runs the frozen ensemble, Grad-CAM, referral rules and retrieval against the
development-only gallery, and saves one package per image. This is the single
run of the final models on these test images; nothing is tuned afterwards.
Requires the frozen evidence base, so the evidence IDs in each package come
from the frozen version. Reruns skip packages that exist.

Run:
    python -m scripts.build_stage5_packages --device mps
"""

import argparse
import json

import yaml
from PIL import Image

from src import config
from src.agent.case_package import CaseBuilder
from src.data.datasets import build_image_index

STAGE5 = config.ROOT / "experiments" / "agent" / "stage5"
OUT = STAGE5 / "packages"


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5 case packages.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    evidence = yaml.safe_load((config.ROOT / "evidence" / "evidence_base.yaml").read_text())
    if evidence.get("frozen") is not True:
        raise SystemExit("Freeze the evidence base first (python -m scripts.freeze_evidence).")
    ids = (STAGE5 / "case_ids.txt").read_text().split()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (OUT / f"{i}.json").exists()]
    print(f"Cases: {len(ids)} | to build: {len(todo)} | evidence {evidence['version']}")

    builder = CaseBuilder(fold=None, device=args.device)
    if builder.gallery is None:
        raise SystemExit("Final-model gallery missing (python -m scripts.build_final_gallery).")
    index = build_image_index()
    for n, image_id in enumerate(todo, 1):
        with Image.open(index[image_id]) as im:
            package, _ = builder.build(im.convert("RGB"), image_id=image_id)
        (OUT / f"{image_id}.json").write_text(json.dumps(package, indent=1))
        if n % 20 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}")
    print(f"Wrote {OUT.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
