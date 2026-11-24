from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse
import mlflow
import io
from pathlib import Path
from PIL import Image
import torch

from mnist.data import transform

app = FastAPI()

STATIC_DIR = Path(__file__).parent / "static"


def model_load(run_id = "c6000efc9905471ca3c60e16f66f9e02"):
    model_uri = f"runs:/{run_id}/mnist_model"
    model = mlflow.pytorch.load_model(model_uri)
    model.to("cpu")
    model.eval()
    return model

model = model_load()

@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/predict")
async def predict(file: UploadFile):
    contents = await file.read()
    # 1. bajty -> obrazek PIL (io.BytesIO i Image.open)
    img = Image.open(io.BytesIO(contents))
    # 2. skala szarości i rozmiar 28 x 28
    img = img.convert("L").resize((28,28))
    # 3. transform zaimportowany z mnist.data
    img = transform(img)
    # 4. wymiar batcha na początku
    img = torch.unsqueeze(img, 0)
    # 5. torch.no_grad(): model, potem softmax
    with torch.no_grad():
            pred = model(img)
            pred_digit = pred.argmax(1).item()
            pred_prob = torch.softmax(pred,1)[0].tolist()
    # 6. return słownik: przewidywana cyfra i prawdopodobieństwa jako lista
    return {"predicted_digit": pred_digit,
            "probabilities": {i: round(o, 4) for i, o  in enumerate(pred_prob)}}