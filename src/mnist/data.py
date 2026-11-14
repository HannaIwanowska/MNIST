from pathlib import Path

import torch
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from torchvision.transforms import v2

# katalog data/ w głównym folderze projektu, niezależnie od katalogu roboczego
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])


def get_datasets(root=DATA_DIR):
    mnist_train = datasets.MNIST(root=root, train=True, download=True, transform=transform)
    mnist_test = datasets.MNIST(root=root, train=False, download=True, transform=transform)
    return mnist_train, mnist_test


def get_dataloaders(batch_size=64, root=DATA_DIR):
    mnist_train, mnist_test = get_datasets(root)
    train_dl = DataLoader(mnist_train, batch_size=batch_size, shuffle=True)
    test_dl = DataLoader(mnist_test, batch_size=batch_size, shuffle=True)
    return train_dl, test_dl
