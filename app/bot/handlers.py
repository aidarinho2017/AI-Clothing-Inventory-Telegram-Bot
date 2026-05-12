import io
import logging
import uuid

from PIL import Image
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import ContextTypes

from app.db.session import get_session
from app.services.formatter import format_card
from app.services.matcher import Confirmed, LowConfidence, NotFound, match
from app.services.vector_search import get_item

logger = logging.getLogger(__name__)

PICK_PREFIX = "pick:"
PICK_NONE = "pick:none"


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None:
        return
    await update.message.reply_text(
        "👋 Send me a photo of a clothing item and I'll look it up in the inventory."
    )


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    if msg is None or not msg.photo:
        return

    await msg.chat.send_action(ChatAction.TYPING)

    # `photo` is a list of PhotoSize at different resolutions; the last is the largest.
    photo = msg.photo[-1]
    tg_file = await photo.get_file()
    data = bytes(await tg_file.download_as_bytearray())

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        logger.exception("Could not decode incoming photo")
        await msg.reply_text("⚠️ I couldn't read that image. Please try another photo.")
        return

    try:
        result = await match(img)
    except Exception:
        logger.exception("Matcher failed")
        await msg.reply_text("⚠️ Something went wrong on my side. Please try again.")
        return

    if isinstance(result, Confirmed):
        await msg.reply_html(format_card(result.item, result.confidence))
        return

    if isinstance(result, LowConfidence):
        buttons = [
            [InlineKeyboardButton(f"✅ {c.name}", callback_data=f"{PICK_PREFIX}{c.id}")]
            for c in result.top2
        ]
        buttons.append([InlineKeyboardButton("❌ Neither", callback_data=PICK_NONE)])
        await msg.reply_html(
            f"🤔 I'm only {result.confidence:.0%} sure. Did you mean one of these?",
            reply_markup=InlineKeyboardMarkup(buttons),
        )
        return

    if isinstance(result, NotFound):
        await msg.reply_text(f"🚫 {result.reason}")
        return


async def on_pick(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query is None or query.data is None:
        return
    # Always answer the callback to dismiss the loading spinner on the client.
    await query.answer()

    if query.data == PICK_NONE:
        await query.edit_message_text(
            "👍 Got it — please retake the photo with better lighting or a clearer angle."
        )
        return

    raw_id = query.data[len(PICK_PREFIX):]
    try:
        item_id = uuid.UUID(raw_id)
    except ValueError:
        await query.edit_message_text("⚠️ Invalid selection.")
        return

    async with get_session() as session:
        item = await get_item(session, item_id)
        if item is None:
            await query.edit_message_text("⚠️ That item is no longer in inventory.")
            return
        # Confidence is "user-confirmed" here.
        await query.edit_message_text(
            format_card(item, confidence=1.0), parse_mode=ParseMode.HTML
        )


async def on_document_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """If the user sends the picture as a file/document, ask them to resend as a photo."""
    if update.message is None:
        return
    await update.message.reply_text(
        "📎 Please send the image as a *photo*, not as a file.",
    )
