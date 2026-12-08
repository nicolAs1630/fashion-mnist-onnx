# API Fashion-MNIST Autoencoder

API FastAPI + ONNX Runtime para reconstruir imágenes Fashion-MNIST de 28x28 en escala de grises.

## Contenido
- `app.py`: endpoints `/health`, `/predict` y documentación en `/docs`.
- `requirements.txt`: dependencias para Python 3.11.
- `model.onnx`: modelo exportado desde el notebook.

## Entrada
`POST /predict` recibe JSON con `imagen`: matriz 28x28 o lista de 784 números en [0,1]. Devuelve la reconstrucción como matriz 28x28 y vector plano. Usa el mismo preprocesamiento del entrenamiento: 28x28, escala de grises, normalización [0,1] y vector de 784 valores.

## Ejecutar
```bash
pip install -r requirements.txt
uvicorn app:app --reload
```
Abre `http://127.0.0.1:8000/docs`.

## Render
Build: `pip install -r requirements.txt`
Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`
Variable: `PYTHON_VERSION=3.11.9`
Conecta el repositorio público de GitHub, rama `main`.
