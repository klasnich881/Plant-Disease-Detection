import copy
import time

import torch
import torch.nn as nn

from src.model import build_mobilenetv2, set_backbone_trainable


def train_one_epoch(model, dataloader, criterion, optimizer, device) -> float:
    model.train()
    running_loss = 0.0
    total_samples = 0

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / total_samples


def validate_one_epoch(model, dataloader, criterion, device) -> tuple:
    model.eval()
    running_loss = 0.0
    correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total_samples += batch_size

    avg_loss = running_loss / total_samples
    accuracy = correct / total_samples
    return avg_loss, accuracy


def tune_and_train_mobilenet(
    train_loader,
    val_loader,
    lr_candidates: list,
    max_epochs: int,
    device,
    num_classes: int = 5,
    freeze_warmup_epochs: int = 3,
):
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_model_weights = None
    best_config = {}
    best_train_time = 0.0

    for lr in lr_candidates:
        print(f"\n--- Fine-tuning MobileNetV2 (lr={lr}, max_epochs={max_epochs}) ---")
        model = build_mobilenetv2(
            num_classes=num_classes,
            pretrained=True,
            freeze_features=True,
        ).to(device)

        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr,
        )

        if device.type == "cuda":
            torch.cuda.synchronize()
        run_start = time.perf_counter()

        run_best_acc = -1.0
        run_best_epoch = 0
        run_best_weights = None
        run_best_time = 0.0

        for epoch in range(1, max_epochs + 1):
            # Unfreeze backbone after initial classifier warmup epochs
            if epoch == freeze_warmup_epochs + 1:
                set_backbone_trainable(model, True)
                optimizer = torch.optim.Adam(model.parameters(), lr=lr * 0.1)
                print(f"Epoch {epoch}: Unfroze feature extractor (lr -> {lr * 0.1})")

            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - run_start

            print(
                f"Epoch [{epoch:02d}/{max_epochs:02d}] "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
            )

            if val_acc > run_best_acc:
                run_best_acc = val_acc
                run_best_epoch = epoch
                run_best_weights = copy.deepcopy(model.state_dict())
                run_best_time = elapsed

        if run_best_acc > best_val_acc:
            best_val_acc = run_best_acc
            best_model_weights = run_best_weights
            best_train_time = run_best_time
            best_config = {
                "learning_rate": lr,
                "best_epoch": run_best_epoch,
                "freeze_warmup_epochs": freeze_warmup_epochs,
                "best_val_accuracy": float(best_val_acc),
            }

    best_model = build_mobilenetv2(num_classes=num_classes, pretrained=False).to(device)
    best_model.load_state_dict(best_model_weights)

    print(
        f"\nSelected Best Config: lr={best_config['learning_rate']}, "
        f"epoch={best_config['best_epoch']} (Val Acc: {best_val_acc:.4f})"
    )
    return best_model, best_config, best_train_time