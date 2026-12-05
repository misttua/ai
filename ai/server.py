import asyncio
import hashlib
import io
import json
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
import onnxruntime as ort
from dotenv import load_dotenv
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from PIL import Image

load_dotenv()

API_KEY = os.getenv("API_KEY", "").strip()
MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/poketwo_model.onnx"))
LABELS_PATH = Path(os.getenv("LABELS_PATH", "artifacts/labels.json"))
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
INTRA_THREADS = int(os.getenv("ORT_INTRA_THREADS", "2"))
INTER_THREADS = int(os.getenv("ORT_INTER_THREADS", "1"))
CACHE_SIZE = int(os.getenv("CACHE_SIZE", "2048"))
# Temperature < 1.0 sharpens confidence scores flattened by label smoothing
# without changing which Pokemon is predicted.
SOFTMAX_TEMPERATURE = max(0.05, float(os.getenv("SOFTMAX_TEMPERATURE", "0.6")))

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"ONNX model not found at {MODEL_PATH}. "
        "Unzip your artifacts.zip into the artifacts/ folder first."
    )
if not LABELS_PATH.exists():
    raise FileNotFoundError(
        f"labels.json not found at {LABELS_PATH}. "
        "Unzip your artifacts.zip into the artifacts/ folder first."
    )

meta = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
LABELS: list[str] = meta["labels"]
IMAGE_SIZE: int = int(meta.get("image_size", 224))
MODEL_NAME: str = meta.get("model", "mobilenet_v3_large")

sess_opts = ort.SessionOptions()
sess_opts.intra_op_num_threads = INTRA_THREADS
sess_opts.inter_op_num_threads = INTER_THREADS
sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

SESSION = ort.InferenceSession(
    str(MODEL_PATH),
    sess_options=sess_opts,
    providers=["CPUExecutionProvider"],
)
INPUT_NAME = SESSION.get_inputs()[0].name

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

EXECUTOR = ThreadPoolExecutor(max_workers=max(2, INTRA_THREADS * 2))
CACHE: OrderedDict[str, tuple[str, float]] = OrderedDict()

app = FastAPI(title="Poketwo AI Server")
http_client = httpx.AsyncClient(timeout=10.0)


def check_auth(
    x_api_key: Optional[str],
    authorization: Optional[str],
    query_key: Optional[str],
) -> None:
    if not API_KEY:
        return
    token = x_api_key or query_key or ""
    if not token and authorization:
        token = authorization.replace("Bearer ", "").strip()
    if token != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def run_inference(img_bytes: bytes) -> tuple[str, float]:
    digest = hashlib.blake2b(img_bytes, digest_size=16).hexdigest()
    cached = CACHE.get(digest)
    if cached is not None:
        CACHE.move_to_end(digest)
        return cached

    img = Image.open(io.BytesIO(img_bytes))
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (49, 51, 56))
        bg.paste(img, mask=img.split()[3])
        img = bg
    else:
        img = img.convert("RGB")

    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr = np.transpose(np.asarray(img, dtype=np.float32) / 255.0, (2, 0, 1))
    arr = ((arr - MEAN) / STD)[None, ...]

    logits = SESSION.run(None, {INPUT_NAME: arr})[0][0]
    scaled = logits / SOFTMAX_TEMPERATURE
    exp = np.exp(scaled - np.max(scaled))
    probs = exp / np.sum(exp)

    pred_idx = int(np.argmax(probs))
    name = LABELS[pred_idx]
    confidence = round(float(probs[pred_idx]) * 100.0, 2)

    CACHE[digest] = (name, confidence)
    if len(CACHE) > CACHE_SIZE:
        CACHE.popitem(last=False)

    return name, confidence


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "model_file": MODEL_PATH.name,
        "classes": len(LABELS),
        "temperature": SOFTMAX_TEMPERATURE,
        "cache_entries": len(CACHE),
    }


@app.post("/predict")
async def predict(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    image: Optional[UploadFile] = File(default=None),
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    check_auth(x_api_key, authorization, request.query_params.get("key"))
    t0 = time.perf_counter()

    upload = file or image
    if upload is not None:
        img_bytes = await upload.read()
    else:
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            body = await request.json()
            url = body.get("url") or body.get("imageUrl") or body.get("image_url")
            if not url:
                raise HTTPException(status_code=400, detail="Missing image file or url")
            resp = await http_client.get(url)
            resp.raise_for_status()
            img_bytes = resp.content
        else:
            img_bytes = await request.body()

    if not img_bytes:
        raise HTTPException(status_code=400, detail="Empty image payload")

    loop = asyncio.get_running_loop()
    try:
        name, confidence = await loop.run_in_executor(EXECUTOR, run_inference, img_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Inference failed: {exc}")

    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "success": True,
        "name": name,
        "confidence": confidence,
        "ms": ms,
    }


if __name__ == "__main__":
    import uvicorn

    print(
        f"[Poketwo-AI] Loaded '{MODEL_NAME}' ({len(LABELS)} classes) "
        f"from {MODEL_PATH} | temp={SOFTMAX_TEMPERATURE}"
    )
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
