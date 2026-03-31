from __future__ import annotations

import asyncio
import logging
import os

from fastapi import FastAPI
from contextlib import asynccontextmanager
from dotenv import load_dotenv

from api.routes import agents, projects
from bot.bot import build_application

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

_bot_app = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _bot_app
    _bot_app = build_application()
    await _bot_app.initialize()
    await _bot_app.start()
    await _bot_app.updater.start_polling(drop_pending_updates=True)
    logger.info("Telegram bot started (polling)")
    yield
    await _bot_app.updater.stop()
    await _bot_app.stop()
    await _bot_app.shutdown()
    logger.info("Telegram bot stopped")


app = FastAPI(
    title="Orchester — AI Agent Orchestration",
    description="Multi-agent AI engineering team bot — configure once, own it forever",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(agents.router, prefix="/api")
app.include_router(projects.router, prefix="/api")


@app.get("/health")
async def health():
    return {"status": "ok", "system": "orchester"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False, timeout_graceful_shutdown=5)
