"""FastAPI para el autoencoder Fashion-MNIST exportado a ONNX."""
from pathlib import Path
from typing import List, Union
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi import UploadFile, File, HTTPException
from PIL import Image
import io
import numpy as np


MODEL_PATH = Path(__file__).with_name("model.onnx")
app = FastAPI(title="Fashion-MNIST Denoising Autoencoder", version="1.0.0")
session = None
input_name = None
output_name = None

class PredictRequest(BaseModel):
    imagen: Union[List[float], List[List[float]]] = Field(..., description="Imagen 28x28 o vector de 784 píxeles normalizados [0,1].")

@app.on_event("startup")
def load_model():
    global session, input_name, output_name
    if not MODEL_PATH.exists():
        return
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

@app.get("/")
def root():
    return {"servicio": "Fashion-MNIST Autoencoder", "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    if session is None:
        return {"status": "error", "detail": "model.onnx no está disponible"}
    return {"status": "ok", "modelo": "cargado", "runtime": "ONNX Runtime"}

@app.post("/predict")
def predict(request: PredictRequest):
    if session is None:
        raise HTTPException(status_code=503, detail="El modelo ONNX no está cargado.")
    arr = np.asarray(request.imagen, dtype=np.float32)
    if arr.size != 784:
        raise HTTPException(status_code=422, detail=f"Se requieren 784 píxeles; se recibieron {arr.size}.")
    if not np.isfinite(arr).all():
        raise HTTPException(status_code=422, detail="La entrada contiene valores no finitos.")
    if arr.min() < 0 or arr.max() > 1:
        raise HTTPException(status_code=422, detail="Los píxeles deben estar en [0,1].")
    try:
        y = session.run([output_name], {input_name: arr.reshape(1, 784)})[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error de inferencia: {exc}") from exc
    y = np.clip(np.asarray(y, dtype=np.float32).reshape(28, 28), 0, 1)
    return {"status": "ok", "shape": [28, 28], "imagen_reconstruida": y.tolist(), "vector_784": y.reshape(-1).tolist()}

@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Debes subir un archivo de imagen.")

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("L")
        image = image.resize((28, 28))

        pixels = np.asarray(image, dtype=np.float32) / 255.0
        input_data = pixels.reshape(1, 784)

        input_name = session.get_inputs()[0].name
        output = session.run(None, {input_name: input_data})[0]

        return {
            "reconstruction": output.reshape(28, 28).tolist()
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"No se pudo procesar la imagen: {exc}")