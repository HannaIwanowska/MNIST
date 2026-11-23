# MNIST: MLP vs CNN

Handwritten digit classification on the MNIST dataset with PyTorch.
The project compares fully connected networks (MLP) with a convolutional network (CNN). Every training run
is tracked in [MLflow](https://mlflow.org/): hyperparameters, per-epoch validation metrics, test metrics,
per-class accuracy and the trained model.

The original 60,000-image training set is split 70/30 into training and validation sets (fixed split, seed 42).
After each epoch the model is evaluated on the validation set, and the weights from the epoch with the lowest
validation loss are kept. That checkpoint is then evaluated once on the 10,000-image test set.

## Results

Runs from the MLflow experiment `MNIST with validation`.

Shared settings: Adam optimizer, learning rate 0.001, batch size 64, 15 epochs, seed 69, trained on GPU (CUDA).

| Model | Configuration | Parameters | Best epoch | Best val accuracy | Test accuracy | Test loss |
|---|---|---:|---:|---:|---:|---:|
| CNN | channels [32, 64], kernel 5, FC 64 | 118,346 | 7 / 15 | 99.11% | **99.12%** | 0.0267 |
| MLP | hidden layers [512, 128] | 468,874 | 7 / 15 | 97.61% | 97.73% | 0.0834 |
| MLP | no hidden layers | 7,850 | 13 / 15 | 91.99% | 92.52% | 0.2672 |

*Best epoch* is the epoch with the lowest validation loss; *best val accuracy* and the test metrics come from
that epoch's weights.

### Discussion

_TODO: description of the experiment._

### Conclusions

_TODO: conclusions._

## Project structure

```
.
├── src/mnist/
│   ├── data.py          # MNIST download, 70/30 train/validation split, DataLoaders
│   ├── model.py         # NeuralNet (MLP) and ConvNet (CNN) with configurable layers
│   └── train.py         # training loop, validation, test evaluation, MLflow logging, CLI
├── scripts/
│   ├── scratch.ipynb    # exploratory notebook: data exploration, first experiments, error analysis
│   └── dataset.py       # empty placeholder
├── main.py              # uv template entry point (not used)
├── pyproject.toml       # project metadata and dependencies
├── uv.lock              # locked dependency versions
└── .python-version      # Python 3.12
```

Created locally when you run the project (ignored by git):

- `data/`: the downloaded MNIST dataset
- `mlflow.db`: the MLflow tracking database (experiments, runs, parameters, metrics)
- `mlruns/`: MLflow artifacts (saved models)

## How to run

### Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Optional: an NVIDIA GPU. PyTorch is installed from the CUDA 13.2 wheel index; without a GPU, training
  runs on the CPU.

### Installation

```bash
git clone https://github.com/HannaIwanowska/MNIST.git
cd MNIST
uv sync
```

### Training

Run all commands from the repository root. MLflow saves runs to `mlflow.db` and `mlruns/` in the current directory.

```bash
# default: MLP with hidden layers [512, 128], 3 epochs
uv run python -m mnist.train

# CNN
uv run python -m mnist.train --architecture cnn --channels 32 64 --kernel 5 --fc-size 64 --epochs 15
```

MNIST is downloaded to `data/` on the first run.

| Argument | Description | Default |
|---|---|---|
| `--architecture` | `mlp` or `cnn` | `mlp` |
| `--hidden-sizes` | MLP hidden layer sizes; the flag with no values means no hidden layers | `512 128` |
| `--channels` | number of channels in each CNN convolutional layer | `32 64` |
| `--kernel` | CNN kernel size | `3` |
| `--fc-size` | size of the CNN fully connected layer | `64` |
| `--lr` | learning rate | `0.001` |
| `--epochs` | number of epochs | `3` |
| `--seed` | random seed for weight initialization and data shuffling | `42` |
| `--experiment` | MLflow experiment name | `MNIST with validation` |

### Reproducing the results

```bash
uv run python -m mnist.train --architecture cnn --channels 32 64 --kernel 5 --fc-size 64 --epochs 15 --seed 69
uv run python -m mnist.train --architecture mlp --hidden-sizes 512 128 --epochs 15 --seed 69
uv run python -m mnist.train --architecture mlp --hidden-sizes --epochs 15 --seed 69
```

Results may differ slightly from the table: GPU computations are not fully deterministic, and runs on the CPU
will not match exactly.

### Viewing results in MLflow

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open http://127.0.0.1:5000 in your browser.
