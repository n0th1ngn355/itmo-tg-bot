import re

KEYWORDS = {
	"ml": ["машин", "machine", "ml", "нейрон", "нейросет", "deep", "tensorflow", "pytorch"],
	"ds": ["data", "данн", "статист", "аналит", "sql", "таблиц", "pandas"],
	"cv": ["computer vision", "cv", "изображ", "opencv", "detector", "segmentation"],
	"nlp": ["nlp", "текст", "язык", "bert", "transformer", "lingu"],
	"mle": ["mlops", "devops", "docker", "kubernetes", "prod", "pipeline"],
	"product": ["продукт", "market", "исслед", "customer", "hypothesis", "a/b", "experi"],
}


def score_background(background):
	b = background.lower()
	scores = {k: 0 for k in KEYWORDS}
	for k, words in KEYWORDS.items():
		for w in words:
			if w in b:
				scores[k] += 1
	return scores


def find_electives(program_data):
	candidates = []
	for sec in program_data.get("sections", []):
		h = (sec.get("header") or "").lower()
		if any(x in h for x in ["электив", "выборн", "по выбору", "track", "траект"]):
			candidates.append(sec.get("text", ""))
	if not candidates:
		# fallback: use all section texts
		candidates = [sec.get("text", "") for sec in program_data.get("sections", [])]
	# split into items by separators
	items = []
	for blob in candidates:
		for line in re.split(r"[\n\r\u2022•\-]\s*", blob):
			line = line.strip()
			if len(line) > 8:
				items.append(line)
	return items[:100]


def recommend(background, dataset, program):
	scores = score_background(background)
	prog = dataset.get(program)
	if not prog:
		return ["Нет данных по этой программе."]
	courses = find_electives(prog)
	if not courses:
		return ["Элективы не найдены на странице программы."]

	def course_score(text):
		t = text.lower()
		val = 0
		for k, s in scores.items():
			if s == 0:
				continue
			for w in KEYWORDS[k]:
				if w in t:
					val += 1 + s
		return val

	ranked = sorted(courses, key=course_score, reverse=True)
	result = [c for c in ranked if course_score(c) > 0][:5]
	if not result:
		# fallback: top few distinct-looking lines
		result = list(dict.fromkeys(ranked[:5]))
	return result


# New: recommendations from RAG knowledge

def extract_candidate_lines(text: str) -> list[str]:
	lines = re.split(r"[\n\r\u2022•\-]\s*", text)
	cleaned = []
	for ln in lines:
		ln2 = ln.strip()
		if len(ln2) >= 8:
			cleaned.append(ln2)
	return cleaned


def recommend_from_rag(background: str, rag_engine, program: str | None) -> list[str]:
	scores = score_background(background)
	if not getattr(rag_engine, "meta", None):
		return ["Индекс RAG пуст. Добавьте материалы и выполните /reindex."]
	candidates: list[str] = []
	prog_markers = []
	if program == "ai":
		prog_markers = [" ai ", " искусствен", " интеллект "]
	elif program == "ai_product":
		prog_markers = [" product ", " продукт", " ai product "]
	for rec in rag_engine.meta:
		text = rec.get("text", "")
		low = f" {text.lower()} "
		if prog_markers and not any(m in low for m in prog_markers):
			continue
		if any(x in low for x in ["электив", "выбор", "track", "траект", "модуль", "курс"]):
			candidates.extend(extract_candidate_lines(text))
	if not candidates:
		# fallback: use all content
		for rec in rag_engine.meta:
			candidates.extend(extract_candidate_lines(rec.get("text", "")))
	if not candidates:
		return ["Не нашёл кандидатных элементов для рекомендаций в базе знаний."]

	def course_score(text):
		t = text.lower()
		val = 0
		for k, s in scores.items():
			if s == 0:
				continue
			for w in KEYWORDS[k]:
				if w in t:
					val += 1 + s
		return val

	ranked = sorted(candidates, key=course_score, reverse=True)
	result = [c for c in ranked if course_score(c) > 0][:6]
	if not result:
		result = list(dict.fromkeys(ranked[:6]))
	return result
