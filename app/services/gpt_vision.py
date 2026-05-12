import base64
import json
import logging
import uuid
from dataclasses import dataclass

from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

from app.config import get_settings
from app.services.vector_search import Candidate

logger = logging.getLogger(__name__)

_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=get_settings().OPENAI_API_KEY)
    return _client


@dataclass(frozen=True)
class VisionDecision:
    matched_id: uuid.UUID | None
    confidence: float
    top2_ids: list[uuid.UUID]
    reasoning: str


class _RawDecision(BaseModel):
    matched_id: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    top2_ids: list[str] = Field(default_factory=list)
    reasoning: str = ""


SYSTEM_PROMPT = (
    "You are a clothing inventory matcher. Given a photo and a list of candidate "
    "inventory items, decide which (if any) the photo depicts. Be strict — color, "
    "pattern, and garment type must agree. Respond ONLY with valid JSON."
)


def _format_candidates(candidates: list[Candidate]) -> str:
    lines = [f"Candidates (top-{len(candidates)} by visual similarity):"]
    for i, c in enumerate(candidates, start=1):
        sizes = ", ".join(f"{k}:{v}" for k, v in c.sizes_available.items()) or "n/a"
        lines.append(
            f"{i}. id={c.id} | name={c.name} | category={c.category or 'n/a'} | "
            f"color={c.color or 'n/a'} | brand={c.brand or 'n/a'} | sizes={sizes} | "
            f"desc={(c.description or '').strip()[:200]}"
        )
    lines.append(
        "\nReturn ONLY JSON matching this schema:\n"
        '{"matched_id": "<uuid or null>", "confidence": <float 0..1>, '
        '"top2_ids": ["<uuid>", "<uuid>"], "reasoning": "<one short sentence>"}\n'
        "Rules:\n"
        "- matched_id null if none plausibly match.\n"
        "- confidence reflects YOUR certainty in matched_id, not the similarity rank.\n"
        "- top2_ids is your two best guesses (used when confidence < 0.7)."
    )
    return "\n".join(lines)


def _parse_uuid(raw: str | None) -> uuid.UUID | None:
    if not raw or raw.lower() == "null":
        return None
    try:
        return uuid.UUID(raw)
    except (ValueError, AttributeError):
        return None


async def rerank(image_bytes: bytes, candidates: list[Candidate]) -> VisionDecision:
    """Ask the vision model which candidate (if any) matches the photo."""
    settings = get_settings()
    b64 = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:image/jpeg;base64,{b64}"
    text = _format_candidates(candidates)

    try:
        resp = await _get_client().chat.completions.create(
            model=settings.OPENAI_VISION_MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": text},
                    ],
                },
            ],
        )
    except Exception:
        logger.exception("OpenAI vision call failed")
        return VisionDecision(None, 0.0, [], "vision call failed")

    raw_content = (resp.choices[0].message.content or "").strip()
    try:
        payload = json.loads(raw_content)
        parsed = _RawDecision.model_validate(payload)
    except (json.JSONDecodeError, ValidationError):
        logger.warning("Could not parse vision response: %r", raw_content[:500])
        return VisionDecision(None, 0.0, [], "unparseable vision response")

    matched = _parse_uuid(parsed.matched_id)
    top2 = [u for u in (_parse_uuid(x) for x in parsed.top2_ids) if u is not None][:2]

    return VisionDecision(
        matched_id=matched,
        confidence=parsed.confidence,
        top2_ids=top2,
        reasoning=parsed.reasoning,
    )
