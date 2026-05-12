"""Create the pgvector extension, the items table, and the HNSW index.

Idempotent: safe to run repeatedly.
"""
import asyncio
import logging

from sqlalchemy import text

from app.db.engine import get_engine
from app.db.models import Base
from app.logging_setup import configure_logging

logger = logging.getLogger("init_db")


async def main() -> None:
    configure_logging()
    engine = get_engine()
    async with engine.begin() as conn:
        logger.info("Ensuring pgvector extension ...")
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

        logger.info("Creating tables (if missing) ...")
        await conn.run_sync(Base.metadata.create_all)

        logger.info("Ensuring HNSW index on items.embedding ...")
        # HNSW can be built on an empty table — unlike IVFFlat — so this is safe pre-seed.
        await conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS items_embedding_hnsw "
                "ON items USING hnsw (embedding vector_cosine_ops)"
            )
        )
    await engine.dispose()
    logger.info("Done.")


if __name__ == "__main__":
    asyncio.run(main())
