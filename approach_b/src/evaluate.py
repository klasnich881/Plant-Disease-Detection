import os
import time

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch


def evaluate_model(model, dataloader, class_names: list, device) -> dict:
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        zero_division=0,
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    per_class = {}
    for idx, class_name in enumerate(class_names):
        per_class[class_name] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1_score": float(f1[idx]),
            "support": int(support[idx]),
        }

    return {
        "accuracy": accuracy,
        "per_class": per_class,
        "macro_avg": {
            "precision": float(macro_p),
            "recall": float(macro_r),
            "f1_score": float(macro_f1),
        },
        "confusion_matrix": cm.tolist(),
    }


def measure_inference_time(test_image_paths: list, transform, model, device) -> float:
    model.eval()

    # Warm up model/GPU once before timing
    if test_image_paths:
        with Image.open(test_image_paths[0]) as img:
            warmup_tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            _ = model(warmup_tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()

    total_time = 0.0
    with torch.no_grad():
        for img_path in test_image_paths:
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()

            with Image.open(img_path) as img:
                rgb_img = img.convert("RGB")
            input_tensor = transform(rgb_img).unsqueeze(0).to(device)
            _ = model(input_tensor)

            if device.type == "cuda":
                torch.cuda.synchronize()
            total_time += time.perf_counter() - start

    return total_time / len(test_image_paths)


def plot_confusion_matrix(conf_matrix, class_names: list, save_path: str) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cm = np.array(conf_matrix)
    short_names = [name.replace("Tomato___", "").replace("_", " ") for name in class_names]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(short_names)),
        yticks=np.arange(len(short_names)),
        xticklabels=short_names,
        yticklabels=short_names,
        title="Approach B (MobileNetV2) Confusion Matrix",
        ylabel="Actual Class",
        xlabel="Predicted Class",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)