
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

# Dataset location
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "dataset" / "chest_xray"

# Image preprocessing
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

def get_data_loaders(batch_size=32):

    full_train_dataset = datasets.ImageFolder(
        DATA_DIR / "train",
        transform=transform
    )

    test_dataset = datasets.ImageFolder(
        DATA_DIR / "test",
        transform=transform
    )

    # Create training and validation split
    targets = full_train_dataset.targets
    indices = list(range(len(targets)))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.15,
        random_state=42,
        stratify=targets
    )

    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_train_dataset, val_indices)

    # Calculate class weights
    train_labels = [targets[i] for i in train_indices]
    counts = Counter(train_labels)

    class_weights = torch.tensor(
        [
            len(train_labels) / (2 * counts[0]),
            len(train_labels) / (2 * counts[1])
        ],
        dtype=torch.float32
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    print("Classes:", full_train_dataset.classes)
    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Testing images:", len(test_dataset))
    print("Class weights:", class_weights.tolist())

    return train_loader, val_loader, test_loader, class_weights

if __name__ == "__main__":
    train_loader, val_loader, test_loader, class_weights = get_data_loaders()

    images, labels = next(iter(train_loader))

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Dataset loader is working successfully!")