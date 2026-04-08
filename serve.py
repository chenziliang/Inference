"""
Wildfire inference service — FastAPI + PyTorch
Dynamic model registry: models are loaded lazily on first use and cached.

Start:
    pip install -r requirements.txt
    uvicorn serve:app --host 0.0.0.0 --port 8000 --workers 1

    # Pre-warm a model at startup (optional):
    uvicorn serve:app --host 0.0.0.0 --port 8000 --workers 1 &
    curl -X POST http://localhost:8000/models/clip/load

NOTE: use --workers 1. Multiple uvicorn workers each load their own model
copies. If you need concurrency, use async endpoints or a process manager
like Gunicorn with a single-worker async loop instead.
"""

import io
import base64
import logging
import threading
from dataclasses import dataclass, field
from typing import Callable

import torch
import torchvision.transforms as T
from PIL import Image
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logger = logging.getLogger("wildfire_serve")
logging.basicConfig(level=logging.INFO)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

@dataclass
class ModelEntry:
    """A loaded model with its inference callable."""
    name: str
    infer: Callable[[list[Image.Image]], list[float]]
    description: str = ""
    device: str = DEVICE


# Registry of loader functions — add new models here without touching /infer
_LOADERS: dict[str, Callable[[], ModelEntry]] = {}

def register_model(name: str, description: str = ""):
    """Decorator to register a model loader function."""
    def decorator(fn: Callable[[], ModelEntry]):
        _LOADERS[name] = fn
        _LOADERS[name].description = description
        return fn
    return decorator


# Thread-safe lazy cache
_cache: dict[str, ModelEntry] = {}
_cache_lock = threading.Lock()


def get_model(name: str) -> ModelEntry:
    """Return cached model, loading it on first request."""
    if name in _cache:
        return _cache[name]

    with _cache_lock:
        if name in _cache:          # double-checked locking
            return _cache[name]

        if name not in _LOADERS:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown model '{name}'. Available: {list(_LOADERS)}"
            )

        logger.info("Loading model '%s' on %s ...", name, DEVICE)
        entry = _LOADERS[name]()
        _cache[name] = entry
        logger.info("Model '%s' loaded and cached.", name)

    return _cache[name]


def unload_model(name: str) -> bool:
    with _cache_lock:
        if name not in _cache:
            return False
        del _cache[name]
        torch.cuda.empty_cache()
        logger.info("Model '%s' unloaded.", name)
    return True


# ---------------------------------------------------------------------------
# Registered models
# ---------------------------------------------------------------------------

@register_model("clip", description="OpenAI CLIP ViT-B/32 — zero-shot wildfire detection")
def _load_clip() -> ModelEntry:
    try:
        import clip as openai_clip
    except ImportError:
        raise RuntimeError(
            "clip not installed — run: "
            "pip install git+https://github.com/openai/CLIP.git"
        )

    model, preprocess = openai_clip.load("ViT-B/32", device=DEVICE)
    model.eval()
    text_tokens = openai_clip.tokenize([
        "aerial view of wildfire burning through forest with flames and smoke",
        "normal green forest landscape with no fire or smoke",
    ]).to(DEVICE)

    def infer(images: list[Image.Image]) -> list[float]:
        tensors = torch.stack([preprocess(img) for img in images]).to(DEVICE)
        with torch.no_grad():
            logits, _ = model(tensors, text_tokens)
            probs = logits.softmax(dim=-1)
        return probs[:, 0].tolist()     # column 0 = wildfire label

    return ModelEntry(name="clip", infer=infer, description="CLIP ViT-B/32 zero-shot")


@register_model("clip-large", description="OpenAI CLIP ViT-L/14 — higher accuracy, slower")
def _load_clip_large() -> ModelEntry:
    try:
        import clip as openai_clip
    except ImportError:
        raise RuntimeError(
            "clip not installed — run: "
            "pip install git+https://github.com/openai/CLIP.git"
        )

    model, preprocess = openai_clip.load("ViT-L/14", device=DEVICE)
    model.eval()
    text_tokens = openai_clip.tokenize([
        "aerial view of wildfire burning through forest with flames and smoke",
        "normal green forest landscape with no fire or smoke",
    ]).to(DEVICE)

    def infer(images: list[Image.Image]) -> list[float]:
        tensors = torch.stack([preprocess(img) for img in images]).to(DEVICE)
        with torch.no_grad():
            logits, _ = model(tensors, text_tokens)
            probs = logits.softmax(dim=-1)
        return probs[:, 0].tolist()

    return ModelEntry(name="clip-large", infer=infer, description="CLIP ViT-L/14 zero-shot")


@register_model("resnet50", description="ResNet50 fine-tuned on FLAME2 dataset")
def _load_resnet50() -> ModelEntry:
    import os
    from torchvision.models import resnet50

    model_path = os.environ.get("RESNET50_PATH", "/opt/models/wildfire_resnet50.pt")
    if not os.path.exists(model_path):
        raise RuntimeError(
            f"ResNet50 weights not found at '{model_path}'. "
            "Set RESNET50_PATH env var to the correct path."
        )

    model = resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval().to(DEVICE)

    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def infer(images: list[Image.Image]) -> list[float]:
        tensors = torch.stack([transform(img) for img in images]).to(DEVICE)
        with torch.no_grad():
            probs = model(tensors).softmax(dim=-1)
        return probs[:, 1].tolist()     # class 1 = wildfire

    return ModelEntry(name="resnet50", infer=infer, description="ResNet50 fine-tuned FLAME2")


@register_model("mobilenet", description="MobileNetV3-Small — lightweight, CPU-friendly")
def _load_mobilenet() -> ModelEntry:
    import os
    from torchvision.models import mobilenet_v3_small

    model_path = os.environ.get("MOBILENET_PATH", "/opt/models/wildfire_mobilenet.pt")

    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 2)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    else:
        logger.warning("MobileNet weights not found at '%s' — using random weights", model_path)

    model.eval().to(DEVICE)

    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def infer(images: list[Image.Image]) -> list[float]:
        tensors = torch.stack([transform(img) for img in images]).to(DEVICE)
        with torch.no_grad():
            probs = model(tensors).softmax(dim=-1)
        return probs[:, 1].tolist()

    return ModelEntry(name="mobilenet", infer=infer, description="MobileNetV3-Small")


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class InferRequest(BaseModel):
    frames: list[str]           # base64-encoded JPEG strings
    model: str = "clip"         # which model to use; loaded lazily on first call


class InferResponse(BaseModel):
    scores: list[float]         # P(wildfire) per frame; -1.0 = decode error
    model: str                  # which model was used


class ModelInfo(BaseModel):
    name: str
    description: str
    loaded: bool


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="Wildfire Inference Service")


def _decode_frame(b64: str) -> Image.Image | None:
    try:
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/infer", response_model=InferResponse)
def infer(req: InferRequest) -> InferResponse:
    if not req.frames:
        return InferResponse(scores=[], model=req.model)

    entry = get_model(req.model)    # loads on first call, cached thereafter

    scores: list[float] = [-1.0] * len(req.frames)
    valid_indices: list[int] = []
    valid_images: list[Image.Image] = []

    for i, b64 in enumerate(req.frames):
        img = _decode_frame(b64)
        if img is not None:
            valid_indices.append(i)
            valid_images.append(img)
        else:
            logger.warning("Frame %d: base64 decode failed", i)

    if not valid_images:
        return InferResponse(scores=scores, model=req.model)

    try:
        raw_scores = entry.infer(valid_images)
        for idx, score in zip(valid_indices, raw_scores):
            scores[idx] = round(score, 4)
    except Exception as e:
        logger.error("Inference error (model=%s): %s", req.model, e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    return InferResponse(scores=scores, model=req.model)


@app.get("/models", response_model=list[ModelInfo])
def list_models() -> list[ModelInfo]:
    """List all registered models and whether they are currently loaded."""
    return [
        ModelInfo(
            name=name,
            description=getattr(loader, "description", ""),
            loaded=name in _cache,
        )
        for name, loader in _LOADERS.items()
    ]


@app.post("/models/{name}/load", response_model=ModelInfo)
def load_model(name: str) -> ModelInfo:
    """Pre-load a model into memory (optional — /infer loads lazily)."""
    entry = get_model(name)
    return ModelInfo(name=entry.name, description=entry.description, loaded=True)


@app.post("/models/{name}/unload", response_model=ModelInfo)
def unload_model_endpoint(name: str) -> ModelInfo:
    """Unload a model from memory to free GPU/RAM."""
    if name not in _LOADERS:
        raise HTTPException(status_code=404, detail=f"Unknown model '{name}'")
    unload_model(name)
    return ModelInfo(
        name=name,
        description=getattr(_LOADERS[name], "description", ""),
        loaded=False,
    )


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "device": DEVICE,
        "loaded_models": list(_cache.keys()),
        "available_models": list(_LOADERS.keys()),
    }
