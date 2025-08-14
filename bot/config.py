import os
from dotenv import load_dotenv


def load_config():
	load_dotenv()
	token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
	if not token:
		raise RuntimeError("TELEGRAM_BOT_TOKEN is not set. Put it in .env or environment.")
	backend = os.getenv("GEN_BACKEND", "ollama").strip()  # ollama | openai
	gen_model = os.getenv("GEN_MODEL", "phi3:mini").strip()  # ollama model name or OpenAI model
	embed_model = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-base").strip()
	return {
		"telegram_token": token,
		"gen_backend": backend,
		"gen_model": gen_model,
		"embed_model": embed_model,
	}
