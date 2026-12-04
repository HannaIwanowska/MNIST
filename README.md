# MNIST digit recognizer: experiments, MLflow and a FastAPI app in Docker

Handwritten digit classification on the MNIST dataset with PyTorch.
The project compares fully connected networks (MLP) with a convolutional network (CNN), with and without
data augmentation. Every training run is tracked in [MLflow](https://mlflow.org/): hyperparameters, per-epoch
validation metrics, test metrics, per-class accuracy and the trained model. The best CNN is served by a small
web API, which can also run in a Docker container.

The original 60,000-image training set is split 70/30 into training and validation sets (fixed split, seed 42).
After each epoch the model is evaluated on the validation set, and the weights from the epoch with the lowest
validation loss are kept. That checkpoint is then evaluated once on the 10,000-image test set.

## Results

Runs from the MLflow experiment `MNIST with validation`. Each configuration was trained with 5 seeds
(5, 23, 42, 69, 88), once without and once with data augmentation. The seed changes weight initialization, the
order of training batches and, with augmentation, the random transformations; the train/validation split stays
the same in every run.

Shared settings: Adam optimizer, learning rate 0.001, batch size 64, 15 epochs, trained on GPU (CUDA).

Data augmentation: each time a training image is loaded, it is randomly rotated by up to ±30° and sheared by up
to ±5°, so the model sees a slightly different version of every image in each epoch. Validation and test images
are not augmented.

### Aggregated results (mean ± standard deviation over 5 seeds)

| Model | Configuration | Augmentation | Parameters | Test accuracy | Best val accuracy | Test loss | Best epoch | Runs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| CNN | channels [32, 64], kernel 5, FC 64 | no | 118,346 | 99.13 ± 0.09% | 99.02 ± 0.07% | 0.0282 ± 0.0046 | 6.6 ± 1.1 | 5 |
| CNN | channels [32, 64], kernel 5, FC 64 | yes | 118,346 | **99.14 ± 0.07%** | 99.14 ± 0.06% | 0.0262 ± 0.0014 | 13.6 ± 1.7 | 5 |
| MLP | hidden layers [512, 128] | no | 468,874 | 97.57 ± 0.16% | 97.47 ± 0.10% | 0.0821 ± 0.0046 | 5.2 ± 1.3 | 5 |
| MLP | hidden layers [512, 128] | yes | 468,874 | 98.33 ± 0.09% | 98.17 ± 0.14% | 0.0556 ± 0.0030 | 13.6 ± 1.5 | 5 |
| MLP | no hidden layers | no | 7,850 | 92.62 ± 0.08% | 91.99 ± 0.05% | 0.2665 ± 0.0006 | 13.0 ± 0.7 | 5 |
| MLP | no hidden layers | yes | 7,850 | 90.08 ± 0.08% | 89.47 ± 0.07% | 0.3419 ± 0.0012 | 12.4 ± 1.7 | 5 |

*Best epoch* is the epoch (out of 15) with the lowest validation loss; *best val accuracy* and the test metrics
come from that epoch's weights. Standard deviation is the sample standard deviation.

### Test accuracy per seed

| Model | Augmentation | Seed 5 | Seed 23 | Seed 42 | Seed 69 | Seed 88 |
|---|---|---:|---:|---:|---:|---:|
| CNN [32, 64], kernel 5 | no | 99.20% | 98.99% | 99.22% | 99.12% | 99.12% |
| CNN [32, 64], kernel 5 | yes | 99.13% | 99.15% | 99.25% | 99.06% | 99.11% |
| MLP [512, 128] | no | 97.51% | 97.68% | 97.62% | 97.73% | 97.33% |
| MLP [512, 128] | yes | 98.41% | 98.43% | 98.23% | 98.25% | 98.34% |
| MLP, no hidden layers | no | 92.69% | 92.59% | 92.71% | 92.52% | 92.61% |
| MLP, no hidden layers | yes | 90.04% | 90.05% | 90.22% | 90.05% | 90.05% |

### Error rate per digit (%, mean over 5 seeds)

Percentage of test images of each digit that the model misclassified. *+ aug* marks the runs with data augmentation.

| Digit | CNN | CNN + aug | MLP [512, 128] | MLP [512, 128] + aug | MLP, no hidden | MLP, no hidden + aug |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.51 | 0.27 | 1.00 | 0.88 | 1.94 | 1.94 |
| 1 | 0.37 | 0.41 | 1.07 | 0.62 | 2.45 | 3.00 |
| 2 | 0.85 | 1.01 | 2.40 | 1.26 | 10.00 | 12.42 |
| 3 | 0.75 | 0.50 | 2.79 | 1.56 | 8.77 | 10.16 |
| 4 | 0.67 | 1.04 | 1.69 | 2.16 | 6.37 | 10.04 |
| 5 | 1.39 | 1.39 | 3.09 | 2.51 | 13.52 | 16.66 |
| 6 | 1.11 | 1.11 | 2.82 | 1.42 | 4.86 | 7.33 |
| 7 | 0.72 | 0.76 | 2.92 | 2.14 | 7.68 | 9.42 |
| 8 | 0.82 | 0.94 | 2.63 | 2.48 | 10.41 | 17.91 |
| 9 | 1.63 | 1.31 | 4.04 | 1.88 | 8.80 | 11.83 |

### Key findings
- A stratified train/validation split was not needed: I checked that the random 70/30 split gives almost identical class proportions in the training and validation sets.

Without data augmentation:
- Adding two hidden layers to the MLP (moving from logistic regression to a neural network) reduced the test error rate about three times, from 7.38% to 2.43%.
- The CNN is the best model, with a mean test accuracy of 99.13%. It makes about 2.8 times fewer errors than the best MLP while having about 4 times fewer parameters (118k vs 469k). Convolutional layers look at small neighbourhoods of pixels and reuse the same filters across the whole image, so the network does not need separate weights for every pixel.
- Both neural networks reached their lowest validation loss around epochs 5–7 and started to overfit afterwards; checkpointing kept the weights from the best epoch. Logistic regression kept improving until around epoch 13, since such a simple model barely overfits.
- The most frequently misclassified digit was 9 for both neural networks and 5 for logistic regression. The digit 1 is easy for every model, even logistic regression, because it is essentially a single straight stroke that a linear model can match well.
- Results are stable across seeds: the standard deviation of test accuracy is at most 0.16 percentage points, much smaller than the differences between models (at least 1.5 percentage points), so the ranking of the models is reliable.

### Effect of data augmentation
- The MLP with hidden layers gained the most: its test accuracy rose from 97.57% to 98.33%, so it makes about 31% fewer errors (error rate 2.43% → 1.67%). The biggest improvement is on the digit 9 (4.04% → 1.88% errors).
- The CNN's test accuracy did not change measurably (99.13% → 99.14%): the difference of 0.01 percentage points is far smaller than the spread between seeds. Its test loss is slightly lower (0.0282 → 0.0262), and errors moved between digits rather than decreasing overall (for example 9: 1.63% → 1.31%, but 4: 0.67% → 1.04%). The CNN is still the best model, but its lead shrank: it now makes about 1.9 times fewer errors than the MLP instead of 2.8 times.
- Logistic regression got worse (92.62% → 90.08%). A linear model is too simple to fit both the original digits and their rotated and sheared versions, and the test images are not augmented, so the harder training data does not pay off.
- The neural networks reached their lowest validation loss much later (around epoch 13–14 instead of 5–7): the training images change in every epoch, so the models overfit much more slowly. Because the best epoch is close to the last (15th) one, longer training might improve the results further.
- The test set is not augmented, so these numbers do not show how much more robust the models became to rotated or slanted handwriting, such as digits drawn in the web app.

### Serving the model: what I learned
- The model with 99% test accuracy recognized digits drawn on the web page poorly: the drawings had inverted colours, were off-centre or small, and had a different stroke width than MNIST digits (a shift in the data distribution). That is why I added a preprocessing step (`preprocess.py`) that makes drawings look like MNIST digits.
- My first version centred the digit by its bounding box. When I ran the MNIST test set through it, accuracy dropped from 99.12% (measured with an earlier CNN trained without augmentation) to 96.53% (7s: 91.7%, 9s: 90.1%), because digits with a "heavy" top were shifted down. The creators of MNIST centred digits by their centre of mass; after this change, accuracy went back to 99.12%.
- Confidence threshold (measured with an earlier CNN trained without augmentation): on the validation set, 98% of correct predictions have a confidence above 0.95, while errors range from 0.35 to 1. Nearly 30% of the errors have a confidence above 0.95, so no reasonable threshold can catch them. A threshold of 0.95 flags 71% of errors and 2.0% of correct predictions; 0.98 flags 85% of errors and 3.3% of correct predictions. After testing on my own handwriting, where the model made more confident mistakes than on MNIST, I chose 0.98: it catches about 14 percentage points more errors at the cost of 1.3 points more unnecessary warnings.
- The model trained with augmentation more often confuses a European-style 1 (with a flag at the top) with a 7. Likely reasons: MNIST contains mostly American handwriting, and rotations of up to ±30° make some 7s look like a 1 with a flag. This is an example of dataset bias that augmentation does not remove.

### Limitations
- MNIST is a simple dataset: digits are centered and have a similar size, so accuracy is likely to drop on more realistic handwriting. Data augmentation is meant to help with that, but its effect on such handwriting was not measured, since all metrics come from the standard MNIST test set. Only rotation and shear were used, with fixed ranges that were not tuned; random shifts and scaling were not tried.
- The learning rate (0.001) was chosen in an earlier experiment with the MLP with hidden layers, before the validation set was introduced, and reused for all models; batch size was not tuned. A separate search on the validation set for each model could improve the results.
- All runs use the same fixed train/validation split, so validation metrics and the chosen best epoch depend on this particular split. Cross-validation (training on several different splits) would give more robust estimates.
- The confidence threshold does not catch errors in which the model is very confident.
- The data reflects mainly American handwriting, so digits written in other styles (such as the European 1) may be recognized worse.
- On Linux and macOS, the CPU-only PyTorch build is installed, so GPU training is configured only for Windows.

### Next steps
- Augmentation: a smaller rotation range, plus random shifts and scaling.
- Longer training: with augmentation, the best epoch was around 13–14 out of 15.
- A button on the web page to correct the predicted label, to collect my own dataset for fine-tuning.
- The MLflow Model Registry instead of a folder path for loading the model.
- Automated tests on GitHub (CI).

## Project structure

```
.
├── src/mnist/
│   ├── data.py            # MNIST download, 70/30 train/validation split, data augmentation, DataLoaders
│   ├── model.py           # NeuralNet (MLP) and ConvNet (CNN) with configurable layers
│   ├── train.py           # training loop, validation, test evaluation, MLflow logging, CLI
│   ├── preprocess.py      # converts an uploaded drawing into an MNIST-style 28×28 tensor
│   ├── api.py             # FastAPI app: drawing page and /predict endpoint
│   └── static/
│       └── index.html     # drawing page served by the API
├── models/mnist_model/    # exported CNN (MLflow model format) loaded by the API
├── scripts/
│   ├── run_baselines.py   # trains the three baseline configurations on several seeds
│   └── scratch.ipynb      # exploratory notebook: data exploration, first experiments, error analysis,
│                          # loading a model from MLflow, comparison of runs across seeds,
│                          # checking the preprocessing on the test set, confidence threshold analysis
├── tests/
│   ├── test_preprocess.py # tests of the image preprocessing
│   ├── test_api.py        # tests of the API endpoints
│   └── data/              # sample MNIST digits as PNG files (the label is in the file name)
├── Dockerfile             # Docker image with the prediction API
├── .dockerignore          # files left out of the Docker build context
├── pyproject.toml         # project metadata and dependencies
├── uv.lock                # locked dependency versions
└── .python-version        # Python 3.12
```

Created locally when you run the project (ignored by git):

- `data/`: the downloaded MNIST dataset
- `mlflow.db`: the MLflow tracking database (experiments, runs, parameters, metrics)
- `mlruns/`: MLflow artifacts (saved models)

## How to run

### Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Optional: an NVIDIA GPU for training on Windows. On Windows, PyTorch is installed from the CUDA 13.2 wheel
  index; on Linux and macOS, the CPU-only build is installed (see `[tool.uv.sources]` in `pyproject.toml`).
  Without CUDA, training runs on the CPU.
- Optional: [Docker](https://www.docker.com/), to run the API in a container.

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

# CNN with data augmentation
uv run python -m mnist.train --architecture cnn --channels 32 64 --kernel 5 --fc-size 64 --epochs 15 --augment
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
| `--seed` | random seed for weight initialization, data shuffling and augmentation | `42` |
| `--experiment` | MLflow experiment name | `MNIST with validation` |
| `--augment` | train with data augmentation (random rotation by up to ±30° and shear by up to ±5° of training images) | off |

### Training all baselines

`scripts/run_baselines.py` trains the three configurations from the results tables for each seed, one after
another, and logs every run to the `MNIST with validation` experiment:

- MLP with no hidden layers
- MLP with hidden layers [512, 128]
- CNN with channels [32, 64], kernel 5 and a fully connected layer of 64

It uses seeds 5, 23, 42, 69 and 88 and trains each run for 15 epochs. `AUGMENT` turns data augmentation on or
off for all runs, like the `--augment` flag; it is currently set to `True`. To change these settings, edit
`CONFIGS`, `SEEDS`, `EPOCHS` and `AUGMENT` at the top of the script.

```bash
uv run python scripts/run_baselines.py
```

### Reproducing the results

The results tables contain 30 runs: 3 configurations × 5 seeds, each trained without and with data augmentation.
One run of `run_baselines.py` (see [Training all baselines](#training-all-baselines)) reproduces 15 of them:
the runs with augmentation when `AUGMENT = True` (the current setting), and the runs without augmentation when
`AUGMENT = False`.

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

### Running tests

```bash
uv run pytest
```

The tests check the image preprocessing (output shape, colour inversion, position and size of the digit, empty
images) and the API (drawing page, error for an empty image, predictions for the sample digits in `tests/data/`).
The API tests load the exported model from `models/mnist_model/`.

### Running the API

`src/mnist/api.py` is a small [FastAPI](https://fastapi.tiangolo.com/) app that serves the model from
`models/mnist_model/`: the CNN with channels [32, 64] and kernel 5, trained with data augmentation
(seed 42, test accuracy 99.25%).

```bash
uv run uvicorn mnist.api:app --reload
```

Then open http://127.0.0.1:8000, draw a digit and see the prediction.

![Drawing page of the MNIST digit recognizer](docs/gif.gif)

| Endpoint | Description |
|---|---|
| `GET /` | drawing page |
| `POST /predict` | takes an image in the form field `file` and returns the prediction |
| `GET /docs` | interactive API documentation generated by FastAPI |

`POST /predict` returns:

- `predicted_digit`: the most likely digit
- `probabilities`: the probability of each digit 0–9, rounded to 4 decimal places
- `confident`: `true` if the highest probability is above 0.98

An empty image returns HTTP 400.

Before prediction, the image is made to look like an MNIST digit (`preprocess.py`): it is converted to grayscale,
inverted if the background is light, cropped to the digit, scaled so that its longer side is 20 pixels, and placed
on a black 28×28 image with its centre of mass in the middle.

To serve a different model saved in the MLflow model format, set the `MODEL_PATH` environment variable to its
directory.

### Running the API with Docker

The `Dockerfile` builds an image that runs the API.
Build the image from the repository root and start a container:

```bash
docker build -t mnist-api .
docker run -d --rm --name mnist -p 8000:8000 mnist-api
```

Then open http://localhost:8000, or send an image from the command line (in Windows PowerShell, use `curl.exe`
instead of `curl`):

```bash
curl -F "file=@tests/data/idx0_label7.png" http://localhost:8000/predict
```

Stop the container with `docker stop mnist`; thanks to `--rm`, it is removed once it stops.

About the image:

- It is based on `python:3.12-slim`. Dependencies are installed with uv exactly as pinned in `uv.lock`, without
  the dev group.
- It uses the CPU-only PyTorch build, so it does not include CUDA libraries; the API runs the model on the CPU.
- The API runs as a non-root user and listens on port 8000.
- `MODEL_PATH` defaults to `/app/models/mnist_model` and can be changed with `docker run -e MODEL_PATH=...`.
- `.dockerignore` keeps the dataset, MLflow files, tests, scripts and the local virtual environment out of the
  build context.
