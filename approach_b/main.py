import json
import os
import random
import sys

import numpy as np
import torch

APPROACH_B_DIR = os.path.abspath(os.path.dirname(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(APPROACH_B_DIR, ".."))
sys.path.insert(0, APPROACH_B_DIR)
sys.path.insert(0, PROJECT_ROOT)

from shared.dataset import create_and_save_splits, load_splits
from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATA_RAW_DIR,
    DATA_SPLITS_PATH,
    DEVICE,
    IMAGE_SIZE,
    LR_CANDIDATES,
    MAX_EPOCHS,
    OUTPUT_MODELS_DIR,
    OUTPUT_RESULTS_DIR,
    RANDOM_SEED,
    SAMPLES_PER_CLASS,
)
from src.dataset import create_dataloaders, get_image_transforms
from src.evaluate import (
    evaluate_model,
    measure_inference_time,
    plot_confusion_matrix,
)
from src.train import tune_and_train_mobilenet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_approach_b_pipeline() -> None:
    set_seed(RANDOM_SEED)
    os.makedirs(OUTPUT_MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_RESULTS_DIR, exist_ok=True)

    if not os.path.isfile(DATA_SPLITS_PATH):
        create_and_save_splits(
            DATA_RAW_DIR,
            DATA_SPLITS_PATH,
            class_names=CLASS_NAMES,
            samples_per_class=SAMPLES_PER_CLASS,
            random_seed=RANDOM_SEED,
        )
    splits = load_splits(DATA_SPLITS_PATH, project_root=PROJECT_ROOT)

    dataloaders = create_dataloaders(splits, BATCH_SIZE)
    print(f"Running Approach B on device: {DEVICE}")

    best_model, best_config, train_time = tune_and_train_mobilenet(
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        lr_candidates=LR_CANDIDATES,
        max_epochs=MAX_EPOCHS,
        device=DEVICE,
        num_classes=len(CLASS_NAMES),
    )

    model_path = os.path.join(OUTPUT_MODELS_DIR, "best_mobilenetv2.pth")
    torch.save(best_model.state_dict(), model_path)
    print(f"Saved best model weights to {model_path}")

    # Evaluate once on the held-out 750-image test split
    test_metrics = evaluate_model(best_model, dataloaders["test"], CLASS_NAMES, DEVICE)
    eval_transform = get_image_transforms(IMAGE_SIZE, is_train=False)
    avg_img_time = measure_inference_time(
        splits["test"]["paths"],
        eval_transform,
        best_model,
        DEVICE,
    )

    cm_path = os.path.join(OUTPUT_RESULTS_DIR, "approach_b_confusion_matrix.png")
    plot_confusion_matrix(test_metrics["confusion_matrix"], CLASS_NAMES, cm_path)

    results = {
        "approach": "Approach B (Fine-Tuned MobileNetV2)",
        "device": str(DEVICE),
        "best_hyperparameters": best_config,
        "timings_seconds": {
            "mobilenet_training_time": float(train_time),
            "avg_processing_time_per_test_image": float(avg_img_time),
        },
        "test_metrics": test_metrics,
    }

    results_path = os.path.join(OUTPUT_RESULTS_DIR, "approach_b_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n--- Approach B Results ---")
    print(f"Test Accuracy:    {test_metrics['accuracy']:.4f}")
    print(f"Macro F1-Score:   {test_metrics['macro_avg']['f1_score']:.4f}")
    print(f"Training Time:    {train_time:.2f} s")
    print(f"Avg Time / Image: {avg_img_time * 1000:.2f} ms")
    print(f"Saved results to {results_path}")


if __name__ == "__main__":
    run_approach_b_pipeline()