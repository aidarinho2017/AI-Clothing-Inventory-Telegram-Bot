from app.bot.telegram_bot import build_application
from app.logging_setup import configure_logging


def main() -> None:
    configure_logging()
    app = build_application()
    app.run_polling(allowed_updates=["message", "callback_query"])


if __name__ == "__main__":
    main()
