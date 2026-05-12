import asyncio
import logging
import threading

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from app.config import get_settings

logger = logging.getLogger(__name__)

_model: CLIPModel | None = None
_processor: CLIPProcessor | None = None
_lock = threading.Lock()


def get_clip() -> tuple[CLIPModel, CLIPProcessor]:
    """Lazy CLIP loader. First call downloads ~600 MB into HF cache."""
    global _model, _processor
    if _model is not None and _processor is not None:
        return _model, _processor
    with _lock:
        if _model is None or _processor is None:
            settings = get_settings()
            logger.info("Loading CLIP model %s ...", settings.CLIP_MODEL_NAME)
            _processor = CLIPProcessor.from_pretrained(settings.CLIP_MODEL_NAME)
            _model = CLIPModel.from_pretrained(settings.CLIP_MODEL_NAME)
            _model.eval()
            logger.info("CLIP ready (dim=%d).", _model.config.projection_dim)
    return _model, _processor


def _embed_sync(img: Image.Image) -> list[float]:
    model, processor = get_clip()
    rgb = img.convert("RGB")
    inputs = processor(images=rgb, return_tensors="pt")
    pixel_values = inputs["pixel_values"]
    with torch.inference_mode():
        # Explicit path: vision_model → pooler_output → visual_projection.
        # More robust across transformers versions than `get_image_features`.
        vision_outputs = model.vision_model(pixel_values=pixel_values)
        pooled = vision_outputs.pooler_output
        features = model.visual_projection(pooled)
    # L2-normalize so cosine == dot product, matching pgvector vector_cosine_ops semantics.
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze(0).tolist()


async def embed_image(img: Image.Image) -> list[float]:
    """Return a 512-dim, L2-normalised CLIP embedding off the event loop."""
    return await asyncio.to_thread(_embed_sync, img)


async def warmup() -> None:
    """Force CLIP weights into memory at startup to avoid first-request latency."""
    await asyncio.to_thread(get_clip)
