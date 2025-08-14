# ITMO Programs Advisor Telegram Bot

Minimal bot with local RAG: uses your static knowledge files, retrieves relevant fragments, and generates answers with a small model (Ollama by default). Also includes simple elective recommendations.

## Setup

1. Python 3.11+ recommended
2. Install deps:
```bash
pip install -r requirements.txt
```
3. Create `.env`:
```
TELEGRAM_BOT_TOKEN=123456:ABC...
# RAG/generation config
GEN_BACKEND=ollama   # ollama | openai
GEN_MODEL=phi3:mini  # for ollama; or e.g. gpt-4o-mini for openai
EMBED_MODEL=intfloat/multilingual-e5-base
EMBED_DEVICE=cpu   # cpu | cuda; set to cpu to avoid CUDA mismatch
```
4. If using Ollama (local LLM), install it and pull the model, e.g.:
```bash
ollama pull phi3:mini
```

## Knowledge ingestion
- Put your materials into the `knowledge/` folder (`.txt`, `.md`, `.pdf`).
- Build the index:
```bash
python -m bot.main  # start the bot
# in Telegram, send /reindex to build embeddings and index
```

## Run
```bash
python -m bot.main
```

## Commands
- /start | /help: help and keyboard
- /program ai | ai_product: choose focus for recommendations
- /recommend <your background>: elective suggestions (uses simple keyword scoring)
- /refresh: update scraped site data for the old recommender
- /reindex: build RAG index from `knowledge/` for Q&A
- Ask free-form questions about ITMO admission and these programs — answers use RAG

## Notes
- Answers are restricted to the given knowledge (RAG). If nothing relevant is found, the bot says so.
- You can run a small local model (e.g., Phi-3 mini) even without GPU, but an NVIDIA GPU speeds it up.

### CUDA note (Windows)
- If you see a message like "GPU is not compatible with the current PyTorch installation":
  - set `EMBED_DEVICE=cpu` in `.env` (embeddings on CPU), or
  - reinstall PyTorch for your CUDA version: https://pytorch.org/get-started/locally/
