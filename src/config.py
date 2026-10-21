"""Central configuration: paths, classes and global settings."""
from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
MASKS_DIR = DATA_DIR / "masks"
CHECKPOINT_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "outputs"

# HAM10000 as downloaded from Kaggle ("Skin Cancer MNIST: HAM10000")
METADATA_FILE = RAW_DIR / "HAM10000_metadata.csv"
IMAGE_DIRS = [
    RAW_DIR / "HAM10000_images_part_1",
    RAW_DIR / "HAM10000_images_part_2",
]

CLEAN_METADATA_FILE = PROCESSED_DIR / "metadata_clean.csv"
SPLITS_FILE = SPLITS_DIR / "splits.csv"

# ---------- Classes ----------
# Fixed order: index i in model outputs always means CLASSES[i]
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
CLASS_NAMES = {
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}

# ---------- Experiment settings ----------
SEED = 42
N_FOLDS = 5          # cross-validation folds inside the 80% train/val set
TEST_FRACTION = 0.2  # held-out test set (lesion-level)
IMAGE_SIZE = 224
