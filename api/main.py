import io
import os
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from model import PalmRipenessInference

app = FastAPI(
    title="Oil Palm FFB Ripeness Classification API",
    description="Inference service powered by EfficientNetV2-S and Grad-CAM explainability.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

CHECKPOINT_PATH = os.getenv("MODEL_CHECKPOINT_PATH", "best_phase2.pth")
inference_engine = PalmRipenessInference(checkpoint_path=CHECKPOINT_PATH)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "device": str(inference_engine.device),
        "checkpoint_loaded": inference_engine.checkpoint_loaded,
    }


@app.post("/predict")
async def predict_ripeness(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a valid image.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode image: {exc}")

    result = inference_engine.predict(image)
    return result
