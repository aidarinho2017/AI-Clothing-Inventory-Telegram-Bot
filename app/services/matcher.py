import io
import logging
from dataclasses import dataclass
from typing import Union

from PIL import Image

from app.config import get_settings
from app.db.models import Item
from app.db.session import get_session
from app.services.clip_embeddings import embed_image
from app.services.gpt_vision import rerank
from app.services.image_compression import compress_image
from app.services.vector_search import Candidate, get_item, search_similar

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Confirmed:
    item: Item
    confidence: float


@dataclass(frozen=True)
class LowConfidence:
    top2: list[Candidate]
    confidence: float


@dataclass(frozen=True)
class NotFound:
    reason: str


MatchResult = Union[Confirmed, LowConfidence, NotFound]


def _pick_top2(candidates: list[Candidate], top2_ids: list) -> list[Candidate]:
    by_id = {c.id: c for c in candidates}
    picked = [by_id[i] for i in top2_ids if i in by_id]
    if len(picked) >= 2:
        return picked[:2]
    # Fall back to filling from the top of the similarity list, preserving order.
    for c in candidates:
        if c not in picked:
            picked.append(c)
        if len(picked) == 2:
            break
    return picked[:2]


async def match(img: Image.Image) -> MatchResult:
    """Run the full pipeline: compress → embed → top-5 → vision rerank → decision."""
    settings = get_settings()

    compressed_bytes, _stats = await compress_image(img)
    # Re-load the compressed image so CLIP sees the exact same bytes the vision model sees.
    compressed_img = Image.open(io.BytesIO(compressed_bytes)).convert("RGB")
    embedding = await embed_image(compressed_img)

    async with get_session() as session:
        candidates = await search_similar(session, embedding, k=10)
        if not candidates:
            return NotFound("Inventory is empty. Run the seed script first.")

        logger.info(
            "top-%d candidates: %s",
            len(candidates),
            ", ".join(f"{c.sku}@{c.distance:.3f}" for c in candidates),
        )

        decision = await rerank(compressed_bytes, candidates)
        logger.info(
            "vision decision: matched=%s conf=%.2f reason=%s",
            decision.matched_id, decision.confidence, decision.reasoning,
        )

        if decision.matched_id is None:
            return NotFound(
                "I couldn't recognise that item. Please retake the photo with better "
                "lighting or a clearer angle."
            )

        if decision.confidence >= settings.MIN_CONFIDENCE_THRESHOLD:
            item = await get_item(session, decision.matched_id)
            if item is None:
                # Model returned an id we don't have — defensive fallback.
                return NotFound("Match was invalidated. Please try again.")
            return Confirmed(item=item, confidence=decision.confidence)

        top2 = _pick_top2(candidates, decision.top2_ids)
        return LowConfidence(top2=top2, confidence=decision.confidence)
