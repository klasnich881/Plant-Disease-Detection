from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE, NUM_WORKERS


def get_image_transforms(image_size: tuple = IMAGE_SIZE, is_train: bool = False):
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class PlantDiseaseDataset(Dataset):
    def __init__(self, image_paths: list, labels: list, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        label = int(self.labels[idx])

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


def create_dataloaders(splits: dict, batch_size: int) -> dict:
    train_dataset = PlantDiseaseDataset(
        splits["train"]["paths"],
        splits["train"]["labels"],
        transform=get_image_transforms(IMAGE_SIZE, is_train=True),
    )
    val_dataset = PlantDiseaseDataset(
        splits["val"]["paths"],
        splits["val"]["labels"],
        transform=get_image_transforms(IMAGE_SIZE, is_train=False),
    )
    test_dataset = PlantDiseaseDataset(
        splits["test"]["paths"],
        splits["test"]["labels"],
        transform=get_image_transforms(IMAGE_SIZE, is_train=False),
    )

    pin_memory = torch.cuda.is_available()

    return {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=pin_memory,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=pin_memory,
        ),
    }