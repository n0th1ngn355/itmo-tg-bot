import os
import json
from typing import List, Dict

import os
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

DATA_DIR = "data"
EMBEDDINGS_PATH = os.path.join(DATA_DIR, "embeddings.npy")
META_PATH = os.path.join(DATA_DIR, "meta.json")


def read_text_file(path: str) -> str:
	with open(path, "r", encoding="utf-8") as f:
		return f.read()


def read_pdf_file(path: str) -> str:
	reader = PdfReader(path)
	texts = []
	for page in reader.pages:
		texts.append(page.extract_text() or "")
	return "\n".join(texts)


def load_knowledge(knowledge_dir: str = "knowledge") -> List[Dict]:
	docs = []
	for root, _, files in os.walk(knowledge_dir):
		for name in files:
			path = os.path.join(root, name)
			ext = ""
			if name.lower().endswith((".txt", ".md")):
				text = read_text_file(path)
			elif name.lower().endswith(".pdf"):
				text = read_pdf_file(path)
			else:
				continue
			if text:
				docs.append({"path": path, "text": text})
	return docs


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
	text = " ".join(text.split())
	chunks = []
	start = 0
	n = len(text)
	while start < n:
		end = min(n, start + chunk_size)
		chunk = text[start:end]
		chunks.append(chunk)
		if end == n:
			break
		start = max(end - overlap, start + 1)
	return chunks


def build_corpus(knowledge_dir: str = "knowledge") -> List[Dict]:
	raw_docs = load_knowledge(knowledge_dir)
	records = []
	for doc in raw_docs:
		chunks = chunk_text(doc["text"])
		for i, ch in enumerate(chunks):
			records.append({
				"id": f"{doc['path']}:::{i}",
				"text": ch,
				"source": doc["path"],
			})
	return records


def _resolve_device() -> str:
	# Prefer explicit env, otherwise auto-detect
	device = os.getenv("EMBED_DEVICE", "").strip().lower()
	if device in ("cpu", "cuda"):
		return device
	try:
		import torch
		return "cuda" if torch.cuda.is_available() else "cpu"
	except Exception:
		return "cpu"


def embed_records(records: List[Dict], model_name: str = "intfloat/multilingual-e5-base"):
	device = _resolve_device()
	model = SentenceTransformer(model_name, device=device)
	texts = [r["text"] for r in records]
	emb = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
	return emb


def persist_index(records: List[Dict], embeddings, data_dir: str = DATA_DIR):
	import numpy as np
	os.makedirs(data_dir, exist_ok=True)
	np.save(EMBEDDINGS_PATH, embeddings)
	with open(META_PATH, "w", encoding="utf-8") as f:
		json.dump(records, f, ensure_ascii=False)


def reindex(knowledge_dir: str = "knowledge", model_name: str = "intfloat/multilingual-e5-base"):
	records = build_corpus(knowledge_dir)
	if not records:
		raise RuntimeError("В каталоге knowledge нет поддерживаемых файлов (.txt/.md/.pdf)")
	emb = embed_records(records, model_name=model_name)
	persist_index(records, emb)
	return len(records)
