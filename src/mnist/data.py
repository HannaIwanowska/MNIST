from pathlib import Path

import torch
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, random_split
from torchvision.transforms import v2

# katalog data/ w głównym folderze projektu, niezależnie od katalogu roboczego
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])


def get_datasets(root=DATA_DIR):
    mnist_train = datasets.MNIST(root=root, train=True, download=True, transform=transform)
    mnist_train, mnist_val = random_split(mnist_train, [0.7, 0.3], generator=torch.Generator().manual_seed(42))
    mnist_test = datasets.MNIST(root=root, train=False, download=True, transform=transform)
    return mnist_train, mnist_val, mnist_test


def get_dataloaders(batch_size=64, root=DATA_DIR):
    mnist_train, mnist_val, mnist_test = get_datasets(root)
    train_dl = DataLoader(mnist_train, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(mnist_val, batch_size=batch_size, shuffle=False)
    test_dl = DataLoader(mnist_test, batch_size=batch_size, shuffle=False)
    return train_dl, val_dl, test_dl
