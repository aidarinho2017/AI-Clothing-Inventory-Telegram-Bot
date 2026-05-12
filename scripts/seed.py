"""Seed the items table from scripts/seed/items.json + scripts/seed/images/*.{png,jpg,jpeg}.

For each record:
  - Look up matching image by SKU
  - Compress + embed via CLIP
  - Upsert by SKU (idempotent)
"""
import asyncio
import json
import logging
from decimal import Decimal
from pathlib import Path

from PIL import Image
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.db.engine import get_engine, get_sessionmaker
from app.db.models import Item
from app.logging_setup import configure_logging
from app.services.clip_embeddings import embed_image
from app.services.image_compression import compress_image

logger = logging.getLogger("seed")

SEED_DIR = Path(__file__).parent / "seed"
ITEMS_JSON = SEED_DIR / "items.json"
IMAGES_DIR = SEED_DIR / "images"
IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def _find_image(sku: str) -> Path | None:
    for ext in IMAGE_EXTS:
        candidate = IMAGES_DIR / f"{sku}{ext}"
        if candidate.exists():
            return candidate
    # Fall back: case-insensitive search.
    for path in IMAGES_DIR.glob("*"):
        if path.stem.lower() == sku.lower() and path.suffix.lower() in IMAGE_EXTS:
            return path
    return None


async def _embed_path(path: Path) -> list[float]:
    img = Image.open(path).convert("RGB")
    compressed_bytes, _ = await compress_image(img)
    from io import BytesIO
    compressed_img = Image.open(BytesIO(compressed_bytes)).convert("RGB")
    return await embed_image(compressed_img)


async def main() -> None:
    configure_logging()
    records = json.loads(ITEMS_JSON.read_text())
    logger.info("Loaded %d records from %s", len(records), ITEMS_JSON)

    sessionmaker = get_sessionmaker()
    seeded = 0
    skipped = 0

    async with sessionmaker() as session:
        for rec in records:
            sku = rec["sku"]
            img_path = _find_image(sku)
            if img_path is None:
                logger.warning("No image found for %s — skipping", sku)
                skipped += 1
                continue

            logger.info("Embedding %s from %s", sku, img_path.name)
            embedding = await _embed_path(img_path)

            stmt = pg_insert(Item).values(
                sku=sku,
                name=rec["name"],
                category=rec.get("category"),
                brand=rec.get("brand"),
                color=rec.get("color"),
                sizes_available=rec.get("sizes_available", {}),
                quantity_total=rec.get("quantity_total", 0),
                retail_price=Decimal(rec["retail_price"]) if rec.get("retail_price") else None,
                purchase_price=Decimal(rec["purchase_price"]) if rec.get("purchase_price") else None,
                supplier=rec.get("supplier"),
                description=rec.get("description"),
                photo_urls=[img_path.name],
                embedding=embedding,
            )
            # ON CONFLICT (sku) DO UPDATE — keep seed idempotent.
            stmt = stmt.on_conflict_do_update(
                index_elements=["sku"],
                set_={
                    "name": stmt.excluded.name,
                    "category": stmt.excluded.category,
                    "brand": stmt.excluded.brand,
                    "color": stmt.excluded.color,
                    "sizes_available": stmt.excluded.sizes_available,
                    "quantity_total": stmt.excluded.quantity_total,
                    "retail_price": stmt.excluded.retail_price,
                    "purchase_price": stmt.excluded.purchase_price,
                    "supplier": stmt.excluded.supplier,
                    "description": stmt.excluded.description,
                    "photo_urls": stmt.excluded.photo_urls,
                    "embedding": stmt.excluded.embedding,
                },
            )
            await session.execute(stmt)
            seeded += 1

        await session.commit()

    await get_engine().dispose()
    logger.info("Seeded %d items (%d skipped due to missing images).", seeded, skipped)


if __name__ == "__main__":
    asyncio.run(main())
