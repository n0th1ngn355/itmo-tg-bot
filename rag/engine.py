import json
import os
from typing import List, Tuple

import numpy as np
import os
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .generator import generate_answer

DATA_DIR = "data"
EMBEDDINGS_PATH = os.path.join(DATA_DIR, "embeddings.npy")
META_PATH = os.path.join(DATA_DIR, "meta.json")



def _resolve_device() -> str:
	device = os.getenv("EMBED_DEVICE", "").strip().lower()
	if device in ("cpu", "cuda"):
		return device
	try:
		import torch
		return "cuda" if torch.cuda.is_available() else "cpu"
	except Exception:
		return "cpu"


class RAGEngine:
	def __init__(self, embed_model_name: str = "intfloat/multilingual-e5-base", backend: str = "ollama", gen_model: str = "phi3:mini"):
		self.embed_model_name = embed_model_name
		self.backend = backend
		self.gen_model = gen_model
		self.embed_model = SentenceTransformer(embed_model_name, device=_resolve_device())
		self.embeddings = None
		self.meta = []

	def load(self):
		if not (os.path.exists(EMBEDDINGS_PATH) and os.path.exists(META_PATH)):
			raise RuntimeError("Индекс не найден. Выполните /reindex после помещения файлов в папку knowledge.")
		self.embeddings = np.load(EMBEDDINGS_PATH)
		with open(META_PATH, "r", encoding="utf-8") as f:
			self.meta = json.load(f)

	def is_in_domain(self, text: str) -> bool:
		q = text.lower()
		keywords = ["итмо", "поступ", "магист", "ai product", "искусствен", "интеллект", "ai"]
		return any(k in q for k in keywords)

	def retrieve(self, question: str, top_k: int = 5) -> List[Tuple[float, dict]]:
		qv = self.embed_model.encode([question], normalize_embeddings=True)
		sims = cosine_similarity(qv, self.embeddings)[0]
		idx = np.argsort(-sims)[:top_k]
		return [(float(sims[i]), self.meta[i]) for i in idx]

	def answer(self, question: str) -> str:
		if not self.is_in_domain(question):
			return "Отвечаю только по вопросам поступления в ИТМО и программам 'ИИ' и 'AI Product'."
		pairs = self.retrieve(question, top_k=5)
		# refuse if low similarity overall
		if not pairs or (pairs and pairs[0][0] < 0.25):
			return "Не нашёл информации в базе знаний. Уточните вопрос или обновите материалы."
		contexts = [p[1]["text"] for p in pairs[:4]]
		try:
			return generate_answer(question, contexts, backend=self.backend, model=self.gen_model)
		except Exception:
			return "Не удалось сгенерировать ответ. Проверьте доступ к модели."
