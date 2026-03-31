from __future__ import annotations

import os
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    filters,
)
from dotenv import load_dotenv
from bot.handlers import (
    cmd_start,
    cmd_agents,
    cmd_workspace,
    cmd_team,
    cmd_addagent,
    handle_message,
    handle_voice,
    handle_callback,
)
from bot.voice import load_models

load_dotenv()

TOKEN = os.environ["TELEGRAM_BOT"]


def build_application() -> Application:
    load_models()  # Load Vosk STT models at startup (logs warnings for missing models)

    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("agents", cmd_agents))
    app.add_handler(CommandHandler("workspace", cmd_workspace))
    app.add_handler(CommandHandler("team", cmd_team))
    app.add_handler(CommandHandler("addagent", cmd_addagent))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    return app
