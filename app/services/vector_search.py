import uuid
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Item


@dataclass(frozen=True)
class Candidate:
    id: uuid.UUID
    sku: str
    name: str
    category: str | None
    brand: str | None
    color: str | None
    sizes_available: dict
    quantity_total: int
    retail_price: Decimal | None
    purchase_price: Decimal | None
    supplier: str | None
    description: str | None
    distance: float


async def search_similar(
    session: AsyncSession, embedding: list[float], k: int = 5
) -> list[Candidate]:
    """Return the k most visually-similar items by cosine distance.

    pgvector's `<=>` is cosine distance when the column uses vector_cosine_ops;
    lower = more similar. Embeddings should already be L2-normalised.
    """
    distance = Item.embedding.cosine_distance(embedding).label("distance")
    stmt = (
        select(Item, distance)
        .where(Item.embedding.isnot(None))
        .order_by(distance.asc())
        .limit(k)
    )
    result = await session.execute(stmt)
    candidates: list[Candidate] = []
    for item, dist in result.all():
        candidates.append(
            Candidate(
                id=item.id,
                sku=item.sku,
                name=item.name,
                category=item.category,
                brand=item.brand,
                color=item.color,
                sizes_available=dict(item.sizes_available or {}),
                quantity_total=item.quantity_total,
                retail_price=item.retail_price,
                purchase_price=item.purchase_price,
                supplier=item.supplier,
                description=item.description,
                distance=float(dist),
            )
        )
    return candidates


async def get_item(session: AsyncSession, item_id: uuid.UUID) -> Item | None:
    return await session.get(Item, item_id)
