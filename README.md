# SkinLesion-AgenticXAI

An Explainable Agentic AI Framework for Skin Lesion Classification with Evidence-Grounded Explanations.
Extends: *Deep Learning Approach to Improve Skin Lesion Classification for Early Skin Cancer Detection* (SIU 2025).

## Setup (Mac, Apple Silicon)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Download **Skin Cancer MNIST: HAM10000** from Kaggle and place it like this:

```
data/raw/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/
└── HAM10000_images_part_2/
```

## Step 1: data preparation and lesion-level splits

Run from the project root:

```bash
python -m src.data.prepare_dataset   # cleans metadata -> data/processed/metadata_clean.csv
python -m src.data.create_splits     # 20% test + 5 folds -> data/splits/splits.csv
pytest -q                            # checks there is no lesion leakage
```

`data/splits/splits.csv` is committed to Git so the Mac and Kaggle always use identical splits.

## Roadmap

1. Data preparation + lesion-level splits ✅
2. Fine-tuning Xception and ViT-B/16 (5-fold CV, then final models)
3. Ensemble + model agreement
4. Grad-CAM / ViT attribution + lesion overlap score
5. Similar-case retrieval + reference knowledge base
6. Bounded agent (tools, verification loop) + baselines B0, B1
7. Evaluation: classification and explanation quality

AI-assisted analysis for research only. Not a medical device and not a diagnosis.
