import os
from typing import List

DOMAIN_SYSTEM_PROMPT = (
	"Ты — помощник по поступлению в ИТМО на магистерские программы 'ИИ' и 'AI Product'. "
	"Отвечай ТОЛЬКО по приведённым фрагментам контекста. Если информации недостаточно — честно скажи об этом. "
	"Игнорируй вопросы вне темы (не про ИТМО/поступление/эти программы) и вежливо отказывай. Говори кратко и по делу."
)


def build_prompt(question: str, contexts: List[str]) -> List[dict]:
	context_block = "\n\n".join(f"Фрагмент {i+1}: {c}" for i, c in enumerate(contexts))
	user_msg = (
		"Контекст (используй ТОЛЬКО это):\n" + context_block +
		"\n\nВопрос: " + question +
		"\n\nФормат ответа: кратко, по пунктам при необходимости; в конце укажи источники (пусть будут номера фрагментов)."
	)
	return [
		{"role": "system", "content": DOMAIN_SYSTEM_PROMPT},
		{"role": "user", "content": user_msg},
	]


def generate_ollama(model: str, messages: List[dict]) -> str:
	import ollama
	resp = ollama.chat(model=model, messages=messages)
	return resp.get("message", {}).get("content", "")


def generate_openai(model: str, messages: List[dict]) -> str:
	from openai import OpenAI
	client = OpenAI()
	resp = client.chat.completions.create(model=model, messages=messages)
	return resp.choices[0].message.content


def generate_answer(question: str, contexts: List[str], backend: str = "ollama", model: str = "phi3:mini") -> str:
	messages = build_prompt(question, contexts)
	if backend == "openai":
		return generate_openai(model, messages)
	return generate_ollama(model, messages)
