import os

# ── Wheat Head (Kaggle: wheat-head-for-superai-3) ────────────────────────────
# Works on both Kaggle notebooks (/kaggle/working) and Google Colab (/content).
KAGGLE_COMPETITION = "wheat-head-for-superai-3"
ON_KAGGLE = os.path.isdir("/kaggle/working")
WORKING_DIR = "/kaggle/working" if ON_KAGGLE else "/content"
SOURCE_DATASET = os.path.join(WORKING_DIR, "wheat_yolo")          # written by wheat_prep.py
KAGGLE_TEST_DIR = os.path.join(SOURCE_DATASET, "kaggle_test", "images")

# Images are 512x512 with small objects: rfdetr-small trains at native 512.
DEFAULT_MODEL = "rfdetr-small"
DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 8
DEFAULT_LR = 1e-4
DEFAULT_GRAD_ACCUM = 2
DEFAULT_GRADIENT_CHECKPOINTING = True

DEFAULT_CONF_THRESHOLD = 0.5
DEFAULT_IOU_THRESHOLD = 0.5

OUTPUTS_DIR = "outputs"
