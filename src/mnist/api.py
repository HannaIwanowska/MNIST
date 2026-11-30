from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse
import mlflow
import io
from pathlib import Path
from PIL import Image
import torch

from mnist.preprocess import preprocess

app = FastAPI()

STATIC_DIR = Path(__file__).parent / "static"
MLFLOW_DB = Path(__file__).resolve().parents[2] / "mlflow.db"
CONFIDENCE_THRESHOLD = 0.98

mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")


def model_load(run_id = "3e7c0f51f22d40ef94cca3db2380ce64"):
    model_uri = f"runs:/{run_id}/mnist_model"
    model = mlflow.pytorch.load_model(model_uri)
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

