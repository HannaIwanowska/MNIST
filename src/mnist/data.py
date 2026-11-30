from pathlib import Path

import torch
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, random_split, Subset
from torchvision.transforms import v2, RandomAffine

# katalog data/ w głównym folderze projektu, niezależnie od katalogu roboczego
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
AUG_DEGREES = (-30, 30)
AUG_SHEAR = (-5, 5)

transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
transform_augmented =  v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), RandomAffine(
    degrees=AUG_DEGREES,  # Rotation range
    # translate=(0.1, 0.1),  # Translation range (as a fraction of total size)
    # scale=(0.8, 1.2),  # Scale range
    shear=AUG_SHEAR  # Shear range)
)])

def get_datasets(root=DATA_DIR, augment=False):
    mnist_train = datasets.MNIST(root=root, train=True, download=True, transform=transform)
    mnist_train, mnist_val = random_split(mnist_train, [0.7, 0.3], generator=torch.Generator().manual_seed(42))
    if augment == True:
        mnist_train_aug = datasets.MNIST(root=root, train=True, download=True, transform=transform_augmented)
        mnist_train = Subset(mnist_train_aug, mnist_train.indices)
    mnist_test = datasets.MNIST(root=root, train=False, download=True, transform=transform)
    return mnist_train, mnist_val, mnist_test


def get_dataloaders(batch_size=64, root=DATA_DIR, augment=False):
    mnist_train, mnist_val, mnist_test = get_datasets(root, augment)
    train_dl = DataLoader(mnist_train, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(mnist_val, batch_size=batch_size, shuffle=False)
    test_dl = DataLoader(mnist_test, batch_size=batch_size, shuffle=False)
    return train_dl, val_dl, test_dl
