# Clothing Inventory Telegram Bot (MVP)

A store owner sends a clothing photo to a Telegram bot. The bot identifies
the item using CLIP visual similarity + an OpenAI vision model, then replies
with stock, sizes, prices, and supplier.

## Architecture

1. **Image compression** (Pillow) — resize longest side to 512 px, JPEG q=75
   (drops to 60 if still >200 KB), to reduce vision-API cost.
2. **CLIP embedding** (`openai/clip-vit-base-patch32` via HuggingFace) →
   512-dim vector, L2-normalized.
3. **pgvector top-5** search (cosine distance, HNSW index).
4. **OpenAI vision** re-ranks the 5 candidates against the photo and returns
   a JSON decision (`matched_id`, `confidence`, `top2_ids`).
5. **Matcher** returns one of `Confirmed`, `LowConfidence`, `NotFound`.
6. **Telegram bot** sends a formatted card, or inline buttons for the
   low-confidence case, or a retake-photo message.

## Setup

### 1. Get a Telegram bot token

Open `@BotFather` in Telegram → `/newbot` → copy the token.

### 2. Configure environment

```bash
cp .env.example .env
# fill in TELEGRAM_BOT_TOKEN, OPENAI_API_KEY
# optionally set TELEGRAM_ALLOWED_USER_IDS=<your-numeric-id>
#   (find it via @userinfobot — recommended so strangers can't query stock)
```

### 3. Install Python deps

Python 3.11+ required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> First import of `transformers` + `torch` will download the CLIP model
> (~600 MB) to `~/.cache/huggingface/` on first use.

### 4. Start the database

```bash
docker compose up -d
```

### 5. Initialise schema + index

```bash
python -m scripts.init_db
```

### 6. Drop seed images

Place 20 product photos in `scripts/seed/images/` named by SKU,
e.g. `SKU-001.jpg`, `SKU-002.png`. The expected SKUs and suggested
search terms are listed in `scripts/seed/items.json` (each record has a
`search_hint` field — e.g. *"red cotton hoodie front view"*).

Unsplash, Pexels, or Pixabay are good free sources.

### 7. Seed the database

```bash
python -m scripts.seed
```

Re-running is idempotent (upserts on `sku`).

### 8. Run the bot

```bash
python run.py
```

Console will show:

```
INFO  Warming up CLIP model ...
INFO  CLIP ready.
INFO  Bot started polling.
```

Open the bot in Telegram, send `/start`, then send a clothing photo.

## Response format

```
🏷 Red Cotton Hoodie — SKU-001
📦 In stock: 12 pcs
📐 Sizes: S: 3 | M: 4 | L: 5
💰 Retail: $39.99
💵 Purchase: $18.50
🏭 Supplier: Acme Apparel
🎨 Color: red
📁 Category: hoodies
```

If the vision model isn't confident (<0.70), the bot replies with two
inline buttons (the top-2 candidates) and a "❌ Neither" button. Tap
to confirm.

If nothing plausibly matches, the bot asks for a clearer photo.

## File layout

```
app/
  config.py              # Pydantic Settings (env loader)
  logging_setup.py
  db/                    # async engine, session, ORM model
  services/
    image_compression.py
    clip_embeddings.py   # CLIP singleton + embed_image
    vector_search.py     # pgvector top-k
    gpt_vision.py        # OpenAI rerank call
    matcher.py           # pipeline orchestrator
    formatter.py         # Telegram HTML card
  bot/
    telegram_bot.py      # Application builder + warmup
    handlers.py          # /start, photo, callback
scripts/
  init_db.py
  seed.py
  seed/
    items.json
    images/              # user-supplied photos
run.py                   # python run.py
```

## Troubleshooting

- **`relation "items" does not exist`** — run `python -m scripts.init_db`.
- **`extension "vector" is not available`** — ensure `docker compose` is
  using the `pgvector/pgvector:pg16` image, not plain `postgres:16`.
- **CLIP download is slow** — first run only; cached afterwards.
- **`401 Unauthorized` from OpenAI** — check `OPENAI_API_KEY` in `.env`.
- **Bot never replies** — check `TELEGRAM_BOT_TOKEN`, and if you set
  `TELEGRAM_ALLOWED_USER_IDS`, make sure your Telegram user ID is in it.
