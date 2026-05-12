import logging

from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

from app.bot.handlers import (
    PICK_PREFIX,
    on_document_image,
    on_photo,
    on_pick,
    start,
)
from app.config import get_settings
from app.services.clip_embeddings import warmup

logger = logging.getLogger(__name__)


async def _warmup_clip(_app: Application) -> None:
    logger.info("Warming up CLIP model ...")
    await warmup()
    logger.info("Bot started polling.")


def build_application() -> Application:
    settings = get_settings()

    app = (
        ApplicationBuilder()
        .token(settings.TELEGRAM_BOT_TOKEN)
        .concurrent_updates(2)
        .post_init(_warmup_clip)
        .build()
    )

    # Optional user allowlist — if set, only those user IDs can interact with the bot.
    allowed_ids = settings.allowed_user_ids
    user_filter = filters.User(user_id=allowed_ids) if allowed_ids else filters.ALL

    app.add_handler(CommandHandler("start", start, filters=user_filter))
    app.add_handler(MessageHandler(filters.PHOTO & user_filter, on_photo))
    app.add_handler(
        MessageHandler(filters.Document.IMAGE & user_filter, on_document_image)
    )
    app.add_handler(CallbackQueryHandler(on_pick, pattern=f"^{PICK_PREFIX}"))

    return app
