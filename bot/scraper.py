import os
import json
import re
import requests
from bs4 import BeautifulSoup

PROGRAMS = {
	"ai": "https://abit.itmo.ru/program/master/ai",
	"ai_product": "https://abit.itmo.ru/program/master/ai_product",
}


def fetch(url):
	resp = requests.get(url, timeout=20)
	resp.raise_for_status()
	return resp.text


def clean_text(s):
	if not s:
		return ""
	s = re.sub(r"\s+", " ", s)
	return s.strip()


def parse_program(html, url):
	soup = BeautifulSoup(html, "lxml")
	title_el = soup.find(["h1", "title"]) or soup.find("h1")
	title = clean_text(title_el.get_text(separator=" ")) if title_el else "Программа"

	sections = []
	for header in soup.find_all(["h2", "h3"]):
		head_text = clean_text(header.get_text(" "))
		# collect sibling paragraphs and lists until next header at same level
		content_parts = []
		for sib in header.next_siblings:
			if getattr(sib, "name", None) in ["h2", "h3"]:
				break
			text = ""
			if getattr(sib, "name", None) in ["p", "li", "ul", "ol", "div", "section"]:
				text = clean_text(sib.get_text(" "))
			elif isinstance(sib, str):
				text = clean_text(sib)
			if text:
				content_parts.append(text)
		content = clean_text(" ".join(content_parts))
		if head_text and content:
			sections.append({"header": head_text, "text": content})

	# fallback: if no sections parsed, use main content
	if not sections:
		main = soup.get_text(" ")
		sections = [{"header": title, "text": clean_text(main)[:5000]}]

	return {"url": url, "title": title, "sections": sections}


def build_dataset():
	data = {}
	for key, url in PROGRAMS.items():
		html = fetch(url)
		data[key] = parse_program(html, url)
	return data


def save_dataset(data, path="data/programs.json"):
	os.makedirs(os.path.dirname(path), exist_ok=True)
	with open(path, "w", encoding="utf-8") as f:
		json.dump(data, f, ensure_ascii=False, indent=2)


def refresh(path="data/programs.json"):
	data = build_dataset()
	save_dataset(data, path)
	return data
