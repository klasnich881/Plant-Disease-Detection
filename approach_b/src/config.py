import os
import torch

APPROACH_B_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(APPROACH_B_DIR, ".."))

DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_SPLITS_PATH = os.path.join(PROJECT_ROOT, "data", "splits", "dataset_splits.json")

OUTPUT_MODELS_DIR = os.path.join(APPROACH_B_DIR, "outputs", "models")
OUTPUT_RESULTS_DIR = os.path.join(APPROACH_B_DIR, "outputs", "results")

RANDOM_SEED = 42
SAMPLES_PER_CLASS = 1000

CLASS_NAMES = [
    "Tomato___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Septoria_leaf_spot",
]

IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

BATCH_SIZE = 32
NUM_WORKERS = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LR_CANDIDATES = [1e-3, 1e-4]
MAX_EPOCHS = 15