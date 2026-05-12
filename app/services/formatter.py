import html
from decimal import Decimal

from app.db.models import Item


def _money(value: Decimal | None) -> str:
    return f"{value:.2f}" if value is not None else "n/a"


def _sizes(sizes: dict | None) -> str:
    if not sizes:
        return "n/a"
    return " | ".join(f"{k}: {v}" for k, v in sizes.items())


def _e(value) -> str:
    """HTML-escape and stringify a possibly-None value."""
    return html.escape(str(value)) if value is not None else "n/a"


def format_card(item: Item, confidence: float) -> str:
    """Render the inventory card as Telegram HTML."""
    return (
        f"🏷 <b>{_e(item.name)}</b> — <code>{_e(item.sku)}</code>\n"
        f"📦 In stock: <b>{item.quantity_total}</b> pcs\n"
        f"📐 Sizes: {_e(_sizes(item.sizes_available))}\n"
        f"💰 Retail price: <b>{_e(_money(item.retail_price))}</b>\n"
        f"💵 Purchase price: {_e(_money(item.purchase_price))}\n"
        f"🏭 Supplier: {_e(item.supplier)}\n"
        f"🎨 Color: {_e(item.color)}\n"
        f"📁 Category: {_e(item.category)}\n"
        f"\n<i>Confidence: {confidence:.0%}</i>"
    )
