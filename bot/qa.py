import json
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def normalize(text):
	if not text:
		return ""
	text = text.lower()
	text = re.sub(r"\s+", " ", text)
	return text.strip()


class QAIndex:
	def __init__(self):
		self.vectorizer = None
		self.matrix = None
		self.docs = []

	def load_data(self, path="data/programs.json"):
		if not os.path.exists(path):
			return {}
		with open(path, "r", encoding="utf-8") as f:
			return json.load(f)

	def build(self, data):
		corpus = []
		docs = []
		for program_key, program in data.items():
			for sec in program.get("sections", []) or program.get("sections", []):
				text = sec.get("text", "")
				header = sec.get("header", "")
				chunk = f"{program.get('title','')} {header}. {text}"
				corpus.append(normalize(chunk))
				docs.append({
					"program": program_key,
					"header": header,
					"url": program.get("url", ""),
					"text": text,
				})
		self.vectorizer = TfidfVectorizer(max_df=0.8, min_df=1, ngram_range=(1, 2))
		self.matrix = self.vectorizer.fit_transform(corpus) if corpus else None
		self.docs = docs

	def answer(self, question, program=None, top_k=3, threshold=0.22):
		if self.matrix is None or not self.docs:
			return "Данные ещё не загружены. Используйте /refresh."
		qv = self.vectorizer.transform([normalize(question)])
		sims = cosine_similarity(qv, self.matrix)[0]
		# filter by program if specified
		indices = list(range(len(self.docs)))
		if program:
			indices = [i for i in indices if self.docs[i]["program"] == program]
			if not indices:
				return "Нет данных по выбранной программе. Попробуйте /program ai или /program ai_product."
		# pick top
		ranked = sorted(indices, key=lambda i: sims[i], reverse=True)[:top_k]
		best = ranked[0] if ranked else None
		if best is None or sims[best] < threshold:
			return "Не нашёл ответа в учебных планах. Задайте вопрос иначе или уточните программу."
		doc = self.docs[best]
		prefix = f"[{doc['header']}] " if doc.get("header") else ""
		snippet = doc.get("text", "")
		if len(snippet) > 600:
			snippet = snippet[:600].rsplit(" ", 1)[0] + "…"
		return f"{prefix}{snippet}\nИсточник: {doc.get('url','')}"
