# Orchester

A fully autonomous AI engineering team bot for Telegram.
Clone it, configure it, and it's yours.

## Quick Start

1. Clone this repo
2. Copy `.env.example` to `.env` and fill in:
   - `CEO_NAME` — your name (the bot will call you by this)
   - `TELEGRAM_BOT` — your Telegram bot token
   - `WORKSPACE_PATH` — where projects will be created on disk
   - `OLLAMA_URL` — your Ollama server (default: localhost:11434)
3. Edit `config/agents.json` to configure your AI agents:
   - Each agent has a `backend` (ollama or anthropic), `model`, and optional `api_key`
   - You can rename agents, swap models, or add new ones
4. Install dependencies: `pip install -r requirements.txt`
5. Run: `python main.py`

## Commands

- `/start` — start the bot
- `/agents` — check which models are loaded
- `/team` — ask each agent what they can do (saves to memory)
- `/workspace` — list generated projects
- `/addagent` — instructions for adding a custom agent

## Adding Your Own Agent

Edit `config/agents.json`. Each agent entry:

```json
{
  "key": "my_agent",
  "display_name": "MyAgent",
  "role": "What this agent does — shown to the PM",
  "backend": "ollama",
  "model": "llama3:latest",
  "ollama_url": "http://localhost:11434",
  "api_key": null
}
```

Supported backends: `ollama`, `anthropic`, `openai`
