import asyncio
import io
import logging
from dataclasses import dataclass

from PIL import Image

logger = logging.getLogger(__name__)

MAX_LONGEST_SIDE = 512
PRIMARY_QUALITY = 75
FALLBACK_QUALITY = 60
SIZE_THRESHOLD_BYTES = 200_000


@dataclass(frozen=True)
class CompressionStats:
    orig_bytes: int
    final_bytes: int
    width: int
    height: int
    quality: int


def _compress_sync(img: Image.Image) -> tuple[bytes, CompressionStats]:
    # Estimate original size by re-encoding without resize — cheap and accurate enough for logging.
    orig_buf = io.BytesIO()
    rgb = img.convert("RGB")
    rgb.save(orig_buf, format="JPEG", quality=95)
    orig_bytes = orig_buf.tell()

    work = rgb.copy()
    work.thumbnail((MAX_LONGEST_SIDE, MAX_LONGEST_SIDE), Image.LANCZOS)

    out = io.BytesIO()
    work.save(out, format="JPEG", quality=PRIMARY_QUALITY, optimize=True)
    data = out.getvalue()
    quality = PRIMARY_QUALITY

    # If still too large, re-encode at lower quality.
    if len(data) > SIZE_THRESHOLD_BYTES:
        out = io.BytesIO()
        work.save(out, format="JPEG", quality=FALLBACK_QUALITY, optimize=True)
        data = out.getvalue()
        quality = FALLBACK_QUALITY

    stats = CompressionStats(
        orig_bytes=orig_bytes,
        final_bytes=len(data),
        width=work.width,
        height=work.height,
        quality=quality,
    )
    return data, stats


async def compress_image(img: Image.Image) -> tuple[bytes, CompressionStats]:
    """Resize+JPEG-encode an image for vision-API use, off the event loop."""
    data, stats = await asyncio.to_thread(_compress_sync, img)
    logger.info(
        "compression: %d KB → %d KB @ q=%d (%dx%d)",
        stats.orig_bytes // 1024,
        stats.final_bytes // 1024,
        stats.quality,
        stats.width,
        stats.height,
    )
    return data, stats
