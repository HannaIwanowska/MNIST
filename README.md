# MNIST: MLP vs CNN

Handwritten digit classification on the MNIST dataset with PyTorch.
The project compares fully connected networks (MLP) with a convolutional network (CNN). Every training run
is tracked in [MLflow](https://mlflow.org/): hyperparameters, per-epoch validation metrics, test metrics,
per-class accuracy and the trained model.

The original 60,000-image training set is split 70/30 into training and validation sets (fixed split, seed 42).
After each epoch the model is evaluated on the validation set, and the weights from the epoch with the lowest
validation loss are kept. That checkpoint is then evaluated once on the 10,000-image test set.

## Results

Runs from the MLflow experiment `MNIST with validation`. Each configuration was trained with 5 seeds
(5, 23, 42, 69, 88). The seed changes weight initialization and the order of training batches; the
train/validation split stays the same in every run.

Shared settings: Adam optimizer, learning rate 0.001, batch size 64, 15 epochs, trained on GPU (CUDA).

### Aggregated results (mean ± standard deviation over 5 seeds)

| Model | Configuration | Parameters | Test accuracy | Best val accuracy | Test loss | Best epoch | Runs |
|---|---|---:|---:|---:|---:|---:|---:|
| CNN | channels [32, 64], kernel 5, FC 64 | 118,346 | **99.13 ± 0.09%** | 99.02 ± 0.07% | 0.0282 ± 0.0046 | 6.6 ± 1.1 | 5 |
| MLP | hidden layers [512, 128] | 468,874 | 97.57 ± 0.16% | 97.47 ± 0.10% | 0.0821 ± 0.0046 | 5.2 ± 1.3 | 5 |
| MLP | no hidden layers | 7,850 | 92.62 ± 0.08% | 91.99 ± 0.05% | 0.2665 ± 0.0006 | 13.0 ± 0.7 | 5 |

*Best epoch* is the epoch (out of 15) with the lowest validation loss; *best val accuracy* and the test metrics
come from that epoch's weights. Standard deviation is the sample standard deviation.

### Test accuracy per seed

| Model | Seed 5 | Seed 23 | Seed 42 | Seed 69 | Seed 88 |
|---|---:|---:|---:|---:|---:|
| CNN [32, 64], kernel 5 | 99.20% | 98.99% | 99.22% | 99.12% | 99.12% |
| MLP [512, 128] | 97.51% | 97.68% | 97.62% | 97.73% | 97.33% |
| MLP, no hidden layers | 92.69% | 92.59% | 92.71% | 92.52% | 92.61% |

### Error rate per digit (%, mean over 5 seeds)

Percentage of test images of each digit that the model misclassified.

| Digit | CNN [32, 64], kernel 5 | MLP [512, 128] | MLP, no hidden layers |
|---:|---:|---:|---:|
| 0 | 0.51 | 1.00 | 1.94 |
| 1 | 0.37 | 1.07 | 2.45 |
| 2 | 0.85 | 2.40 | 10.00 |
| 3 | 0.75 | 2.79 | 8.77 |
| 4 | 0.67 | 1.69 | 6.37 |
| 5 | 1.39 | 3.09 | 13.52 |
| 6 | 1.11 | 2.82 | 4.86 |
| 7 | 0.72 | 2.92 | 7.68 |
| 8 | 0.82 | 2.63 | 10.41 |
| 9 | 1.63 | 4.04 | 8.80 |

### Key findings
- Adding two hidden layers to the MLP (moving from logistic regression to a neural network) reduced the test error rate about three times, from 7.38% to 2.43%.
- The CNN is the best model, with a mean test accuracy of 99.13%. It makes about 2.8 times fewer errors than the best MLP while having about 4 times fewer parameters (118k vs 469k). Convolutional layers look at small neighbourhoods of pixels and reuse the same filters across the whole image, so the network does not need separate weights for every pixel.
- Both neural networks reached their lowest validation loss around epochs 5–7 and started to overfit afterwards; checkpointing kept the weights from the best epoch. Logistic regression kept improving until around epoch 13, since such a simple model barely overfits.
- The most frequently misclassified digit was 9 for both neural networks and 5 for logistic regression. The digit 1 is easy for every model, even logistic regression, because it is essentially a single straight stroke that a linear model can match well.
- Results are stable across seeds: the standard deviation of test accuracy is at most 0.16 percentage points, much smaller than the differences between models (at least 1.5 percentage points), so the ranking of the models is reliable.


### Limitations
- MNIST is a simple dataset: digits are centered and have a similar size, so accuracy is likely to drop on more realistic handwriting. Data augmentation (random shifts, rotations and scaling during training) could make the models more robust to such variations.
- The learning rate (0.001) was chosen in an earlier experiment with the MLP with hidden layers, before the validation set was introduced, and reused for all models; batch size was not tuned. A separate search on the validation set for each model could improve the results.
- All runs use the same fixed train/validation split, so validation metrics and the chosen best epoch depend on this particular split. Cross-validation (training on several different splits) would give more robust estimates.

## Project structure

```
.
├── src/mnist/
│   ├── data.py          # MNIST download, 70/30 train/validation split, DataLoaders
│   ├── model.py         # NeuralNet (MLP) and ConvNet (CNN) with configurable layers
│   └── train.py         # training loop, validation, test evaluation, MLflow logging, CLI
├── scripts/
│   ├── run_baselines.py # trains the three baseline configurations on several seeds
│   └── scratch.ipynb    # exploratory notebook: data exploration, first experiments, error analysis,
│                        # loading a model from MLflow, comparison of runs across seeds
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

### Training all baselines

`scripts/run_baselines.py` trains the three configurations from the results tables for each seed, one after
another, and logs every run to the `MNIST with validation` experiment:

- MLP with no hidden layers
- MLP with hidden layers [512, 128]
- CNN with channels [32, 64], kernel 5 and a fully connected layer of 64

It uses seeds 5, 23, 42, 69 and 88 and trains each run for 15 epochs. To change them, edit `CONFIGS`, `SEEDS`
and `EPOCHS` at the top of the script.

```bash
uv run python scripts/run_baselines.py
```

### Reproducing the results

Running `run_baselines.py` with its default settings (see [Training all baselines](#training-all-baselines))
reproduces all 15 runs from the results tables: 3 configurations × 5 seeds.

```bash
uv run python scripts/run_baselines.py
```

Results may differ slightly from the tables above: GPU computations are not fully deterministic, and runs on the CPU
will not match exactly.

### Viewing results in MLflow

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open http://127.0.0.1:5000 in your browser.
