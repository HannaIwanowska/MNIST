import mlflow

from mnist.data import get_dataloaders
from mnist.train import jeden_run, DEFAULT_EXPERIMENT

CONFIGS = [
    {"architecture": "mlp", "rozmiary": []},
    {"architecture": "mlp", "rozmiary": [512, 128]},
    {"architecture": "cnn", "channels": [32,64], "kernel": 5},
]
SEEDS = [5, 23, 42, 69, 88]
EPOCHS = 15
AUGMENT = True


def main():

    mlflow.set_experiment(DEFAULT_EXPERIMENT)
    train_dl, val_dl, test_dl = get_dataloaders(augment=AUGMENT)
    for seed in SEEDS:
        for config in CONFIGS:
            print(f"Ziarno: {seed}, Config:{config}")
            jeden_run(
                train_dl,
                val_dl,
                test_dl,
                **config,
                seed=seed,
                epochs=EPOCHS,
                augment=AUGMENT
            )


if __name__ == "__main__":
    main()
