"""CLIP image-embedding sidecar.

Loads an OpenCLIP model once at startup and exposes a single endpoint that
turns an uploaded image into a vector. Kept separate from the Go server so
the (heavy) ML dependencies don't have to live in Go.
"""

import io

import open_clip
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

MODEL_NAME = "ViT-B-32-quickgelu"
PRETRAINED = "openai"

app = FastAPI()

device = "cuda" if torch.cuda.is_available() else "cpu"
model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
model.to(device)
model.eval()


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": device}


@app.post("/embed")
async def embed(photo: UploadFile = File(...)):
    raw = await photo.read()
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"invalid image: {e}")

    tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model.encode_image(tensor)
        features = features / features.norm(dim=-1, keepdim=True)

    vector = features.squeeze(0).cpu().tolist()
    return {"vector": vector, "dims": len(vector)}
