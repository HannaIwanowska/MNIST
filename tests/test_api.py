from fastapi.testclient import TestClient
import pytest 
from PIL import Image
import io
from pathlib import Path

from mnist.api import app, is_confident


client = TestClient(app)

DATA_DIR = Path(__file__).parent / "data"

pngs_list = list(DATA_DIR.glob("*.png"))


def test_index():
    response = client.get("/")
    assert response.status_code == 200


def test_empty_400():
    img = Image.new("L", (280,280), 0)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    response = client.post("/predict", files={"file": ("buffer.png", buffer, "image/png")})
    assert response.status_code == 400


@pytest.mark.parametrize("path", pngs_list)
def test_predict_samples(path):
    with open(path, "rb") as f:
        response = client.post("/predict", files={"file": (path.name, f, "image/png")})
    label = int(path.stem.split("_label")[-1])       
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_digit"] == label
    assert len(data["probabilities"]) == 10
    assert sum(data["probabilities"].values()) == pytest.approx(1, abs=1e-3)
    assert max(data["probabilities"], key=data["probabilities"].get) == str(data["predicted_digit"])
    assert type(data["confident"]) is bool


def test_confidence():
    confidence = is_confident(0.6)
    assert confidence == False
