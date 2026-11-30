import argparse
import copy

import mlflow
import torch
from torch import nn

from mnist.data import get_dataloaders, AUG_DEGREES, AUG_SHEAR
from mnist.model import ConvNet, NeuralNet


DEFAULT_EXPERIMENT = "MNIST with validation"


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def train_loop(dataloader, model, loss_fn, optimizer, device):
    model.train()

    for batch, (X, y) in enumerate(dataloader):
        #compute prediction and loss
        X = X.to(device)
        y = y.to(device)

        pred = model(X)
        loss = loss_fn(pred, y)

        #backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            print(f"loss: {loss.item()}")


def evaluate(dataloader, model, loss_fn, device):
    model.eval()
    val_loss, val_accuracy = 0,0
    class_count = torch.zeros(10).to(device)
    class_correct = torch.zeros(10).to(device)

    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            pred = model(X)
            val_loss += loss_fn(pred,y).item()
            val_accuracy += (pred.argmax(1) == y).sum().item()
            class_count += torch.bincount(y, minlength=10)
            class_correct += torch.bincount(y[pred.argmax(1)==y], minlength=10)

    val_loss /= len(dataloader)
    val_accuracy /= len(dataloader.dataset)
    class_accuracy = class_correct/class_count

    return val_loss, val_accuracy, class_accuracy


def jeden_run(train_dl, val_dl, test_dl, 
              architecture = "mlp", rozmiary = [512,128], learning_rate = 0.001, epochs = 3, 
              channels=[32,64], kernel=3, fc_size=64, padding_size=0, seed=42, augment=False):
    device = get_device()
    # pierwsze 5 obrazów ze zbioru treningowego; bez losowania, więc nie zużywa RNG torcha
    input_example = torch.stack([train_dl.dataset[i][0] for i in range(5)]).numpy()

    torch.manual_seed(seed)
    run_name =  f"{architecture}, {rozmiary}" if architecture == "mlp" else f"{architecture}, {channels}, {kernel}"

    with mlflow.start_run(run_name=run_name):
        if architecture == "mlp":
            model = NeuralNet(rozmiary)
            params = {
                "hidden_sizes": rozmiary,
                "hidden_count": len(rozmiary),
            }
        elif architecture == "cnn":
            model = ConvNet(channels, kernel, fc_size, padding_size)
            params = {
                "channels": channels,
                "fc_size": fc_size,
                "padding_size": padding_size,
                "kernel": kernel,
            }

        params.update({
            "architecture": architecture,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "param_count": sum(x.numel() for x in model.parameters()),
            "device": device,
            "random_seed": seed,
            "augmentation": augment,
        })
        if augment:
            params.update({
                "aug_degrees": AUG_DEGREES,
                "aug_shear": AUG_SHEAR,
            })

        
        model.to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        mlflow.log_params(params)


        best_val_accuracy, best_epoch, best_val_loss = 0, 0, float("inf")
        best_weights = None


        for epoch in range(epochs):
            print(f"----- Epoch {epoch} -----")
            train_loop(train_dl, model, loss_fn, optimizer, device)
            val_loss, val_accuracy, class_accuracy = evaluate(val_dl, model, loss_fn, device)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_accuracy = val_accuracy
                best_weights = copy.deepcopy(model.state_dict())
                best_epoch = epoch+1
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_accuracy", val_accuracy, step=epoch)
            # class_accuracy = class_accuracy.cpu().tolist()
            # for cl, acc in enumerate(class_accuracy):
            #     mlflow.log_metric(f"acc_class_{cl}", acc, step=epoch)

        model.load_state_dict(best_weights)
        mlflow.log_metric("best_epoch", best_epoch, step=epoch)
        mlflow.log_metric("best_val_accuracy", best_val_accuracy, step=epoch)

        test_loss, test_accuracy, class_accuracy = evaluate(test_dl, model, loss_fn, device)
        mlflow.log_metric("test_loss", test_loss, step=epoch)
        mlflow.log_metric("test_accuracy", test_accuracy, step=epoch)
        class_accuracy = class_accuracy.cpu().tolist()
        for cl, acc in enumerate(class_accuracy):
            mlflow.log_metric(f"acc_class_{cl}", acc, step=epoch)

        model.cpu()
        model.eval()
        mlflow.pytorch.log_model(model,
                                 name="mnist_model",
                                 input_example=input_example,
                                 serialization_format="pickle")
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Trening MLP/CNN na MNIST z logowaniem do MLflow.")
    parser.add_argument("--architecture", choices=["mlp", "cnn"], default="mlp",
                        help="architektura sieci (domyślnie: %(default)s)")
    parser.add_argument("--hidden-sizes", type=int, nargs="*", default=[512, 128],
                        help="rozmiary warstw ukrytych MLP; sama flaga bez wartości = brak warstw ukrytych (domyślnie: %(default)s)")
    parser.add_argument("--channels", type=int, nargs="+", default=[32, 64],
                        help="liczby kanałów kolejnych warstw konwolucyjnych CNN (domyślnie: %(default)s)")
    parser.add_argument("--kernel", type=int, default=3,
                        help="rozmiar kernela CNN (domyślnie: %(default)s)")
    parser.add_argument("--fc-size", type=int, default=64,
                        help="rozmiar warstwy w pełni połączonej CNN (domyślnie: %(default)s)")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="learning rate (domyślnie: %(default)s)")
    parser.add_argument("--epochs", type=int, default=3,
                        help="liczba epok (domyślnie: %(default)s)")
    parser.add_argument("--seed", type=int, default=42,
                        help="ziarno losowości (domyślnie: %(default)s)")
    parser.add_argument("--experiment", type=str, default=DEFAULT_EXPERIMENT,
                        help="nazwa eksperymentu w MLFlow (domyślnie: %(default)s)")
    parser.add_argument("--augment", action="store_true", 
                        help="dodanie augmentacji do zbioru treningowego")
    return parser.parse_args()


def main():
    args = parse_args()

    mlflow.set_experiment(args.experiment)
    train_dl, val_dl, test_dl = get_dataloaders(augment=args.augment)

    jeden_run(
        train_dl,
        val_dl,
        test_dl,
        architecture=args.architecture,
        rozmiary=args.hidden_sizes,
        learning_rate=args.lr,
        epochs=args.epochs,
        channels=args.channels,
        kernel=args.kernel,
        fc_size=args.fc_size,
        seed=args.seed,
        augment=args.augment
    )


if __name__ == "__main__":
    main()
