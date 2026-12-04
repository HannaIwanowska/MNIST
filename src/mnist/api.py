from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse
import mlflow
import io
from pathlib import Path
from PIL import Image
import torch
import os

from mnist.preprocess import preprocess

app = FastAPI()

STATIC_DIR = Path(__file__).parent / "static"
MODEL_PATH = Path(os.environ.get(
    "MODEL_PATH",
    Path(__file__).resolve().parents[2] / "models" / "mnist_model",
    ))
CONFIDENCE_THRESHOLD = 0.98


def model_load():
    model = mlflow.pytorch.load_model(str(MODEL_PATH))
    model.to("cpu")
    model.eval()
    return model

def is_confident(probs):
    confident = (probs > CONFIDENCE_THRESHOLD)
    return confident
     

model = model_load()

@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/predict")
async def predict(file: UploadFile):
    contents = await file.read()
    img = Image.open(io.BytesIO(contents))
    try:
        img = preprocess(img)
    except ValueError as e:
         raise HTTPException(status_code=400, detail=str(e))
    with torch.no_grad():
            pred = model(img)
            pred_digit = pred.argmax(1).item()
            pred_prob = torch.softmax(pred,1)[0].tolist()
            confident = is_confident(max(pred_prob))
    return {"predicted_digit": pred_digit,
            "probabilities": {i: round(o, 4) for i, o  in enumerate(pred_prob)},
            "confident": confident}

