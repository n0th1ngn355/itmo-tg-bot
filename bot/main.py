import asyncio
import json
import os
from telegram import Update, ReplyKeyboardMarkup, KeyboardButton
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters

from .config import load_config
from .scraper import refresh as refresh_data
from .qa import QAIndex
from .recommender import recommend
from rag.engine import RAGEngine
from rag.ingest import reindex as rag_reindex

DATA_PATH = "data/programs.json"

user_state = {}
qa_index = QAIndex()
dataset_cache = {}
rag_engine: RAGEngine | None = None
rag_ready = False

def build_main_keyboard():
	rows = [
		[KeyboardButton("Выбрать AI"), KeyboardButton("Выбрать AI Product")],
		[KeyboardButton("Рекомендации"), KeyboardButton("Обновить данные")],
		[KeyboardButton("Перестроить индекс")],
	]
	return ReplyKeyboardMarkup(rows, resize_keyboard=True)


def split_message(text: str, chunk_size: int = 3800) -> list[str]:
	chunks: list[str] = []
	s = text or ""
	while s:
		if len(s) <= chunk_size:
			chunks.append(s)
			break
		cut = s.rfind("\n", 0, chunk_size)
		if cut == -1:
			cut = s.rfind(" ", 0, chunk_size)
		if cut == -1:
			cut = chunk_size
		chunks.append(s[:cut])
		s = s[cut:].lstrip()
	return chunks


async def reply_long(update: Update, text: str):
	for part in split_message(text):
		await update.message.reply_text(part)


def load_dataset():
	global dataset_cache
	if os.path.exists(DATA_PATH):
		with open(DATA_PATH, "r", encoding="utf-8") as f:
			dataset_cache = json.load(f)
		qa_index.build(dataset_cache)
	else:
		# first time: fetch
		dataset_cache = refresh_data(DATA_PATH)
		qa_index.build(dataset_cache)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
	uid = update.effective_user.id
	user_state.setdefault(uid, {"program": None, "background": None, "waiting_background": False})
	text = (
		"Привет! Я помогу с выбором между магистратурами ИТМО: AI и AI Product.\n"
		"Команды:\n"
		"/program ai — выбрать программу AI\n"
		"/program ai_product — выбрать программу AI Product\n"
		"/recommend ваш_опыт — рекомендации по элективам (пример: /recommend 2 года в DS, знаю Python и SQL)\n"
		"/refresh — обновить данные с сайта (для рекомендателя)\n"
		"/reindex — переиндексировать локальные материалы в папке knowledge для ответов RAG\n\n"
		"Задавайте вопросы о поступлении — отвечу на базе локальных материалов."
	)
	await update.message.reply_text(text, reply_markup=build_main_keyboard())


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
	await start(update, context)


async def set_program(update: Update, context: ContextTypes.DEFAULT_TYPE):
	uid = update.effective_user.id
	args = context.args
	if not args:
		await update.message.reply_text("Укажите: ai или ai_product")
		return
	choice = args[0].strip().lower()
	if choice not in ("ai", "ai_product"):
		await update.message.reply_text("Не понял. Используйте: /program ai или /program ai_product")
		return
	user_state.setdefault(uid, {"program": None, "background": None, "waiting_background": False})
	user_state[uid]["program"] = choice
	await update.message.reply_text(f"Выбрана программа: {choice}")


async def do_refresh(update: Update, context: ContextTypes.DEFAULT_TYPE):
	await update.message.reply_text("Обновляю данные… это может занять до 10 секунд.")
	data = refresh_data(DATA_PATH)
	global dataset_cache
	dataset_cache = data
	qa_index.build(dataset_cache)
	await update.message.reply_text("Готово. Данные обновлены.")


async def do_reindex(update: Update, context: ContextTypes.DEFAULT_TYPE):
	await update.message.reply_text("Строю индекс из папки knowledge…")
	global rag_engine, rag_ready
	try:
		count = rag_reindex("knowledge")
		if rag_engine is not None:
			rag_engine.load()
		rag_ready = True
		await update.message.reply_text(f"Готово. В индекс добавлено {count} фрагментов.")
	except Exception as e:
		rag_ready = False
		await update.message.reply_text(f"Не удалось построить индекс: {e}")


async def do_recommend(update: Update, context: ContextTypes.DEFAULT_TYPE):
	uid = update.effective_user.id
	state = user_state.get(uid, {"program": None, "waiting_background": False})
	program = state.get("program")
	if not program:
		await update.message.reply_text("Сначала выберите программу: /program ai или /program ai_product")
		return
	background = " ".join(context.args) if context.args else ""
	if not background:
		# switch to background intake mode
		state["waiting_background"] = True
		user_state[uid] = state
		await update.message.reply_text("Кратко опишите ваш опыт и интересы (пример: 2 года ML, Python, SQL, немного CV)")
		return
	items = recommend(background, dataset_cache, program)
	resp = "Рекомендации по элективам:\n- " + "\n- ".join(items)
	await reply_long(update, resp)


async def reply_qa(update: Update, context: ContextTypes.DEFAULT_TYPE):
	uid = update.effective_user.id
	state = user_state.get(uid, {"program": None, "waiting_background": False})
	program = state.get("program")
	text = update.message.text or ""

	# Handle main keyboard actions
	if text == "Выбрать AI":
		user_state.setdefault(uid, {"program": None, "background": None, "waiting_background": False})
		user_state[uid]["program"] = "ai"
		await update.message.reply_text("Выбрана программа: ai")
		return
	if text == "Выбрать AI Product":
		user_state.setdefault(uid, {"program": None, "background": None, "waiting_background": False})
		user_state[uid]["program"] = "ai_product"
		await update.message.reply_text("Выбрана программа: ai_product")
		return
	if text == "Обновить данные":
		data = refresh_data(DATA_PATH)
		global dataset_cache
		dataset_cache = data
		qa_index.build(dataset_cache)
		await update.message.reply_text("Готово. Данные обновлены.")
		return
	if text == "Перестроить индекс":
		await do_reindex(update, context)
		return
	if text == "Рекомендации":
		if not program:
			await update.message.reply_text("Сначала выберите программу: /program ai или /program ai_product")
			return
		state["waiting_background"] = True
		user_state[uid] = state
		await update.message.reply_text("Опишите ваш опыт и интересы (пример: 2 года ML, Python, SQL, немного CV)")
		return

	# Background intake mode
	if state.get("waiting_background"):
		if not program:
			await update.message.reply_text("Сначала выберите программу: /program ai или /program ai_product")
			return
		background = text
		items = recommend(background, dataset_cache, program)
		state["waiting_background"] = False
		user_state[uid] = state
		resp = "Рекомендации по элективам:\n- " + "\n- ".join(items)
		await reply_long(update, resp)
		return

	question = text
	global rag_ready, rag_engine
	if rag_engine is None or not rag_ready:
		await update.message.reply_text("Индекс не готов. Поместите файлы в папку knowledge и выполните /reindex.")
		return
	answer = rag_engine.answer(question)
	await reply_long(update, answer)


async def unknown_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
	await update.message.reply_text("Неизвестная команда. Нажмите кнопку или отправьте /help.")


def main():
	config = load_config()
	load_dataset()
	global rag_engine, rag_ready
	rag_engine = RAGEngine(embed_model_name=config["embed_model"], backend=config["gen_backend"], gen_model=config["gen_model"])
	try:
		rag_engine.load()
		rag_ready = True
	except Exception:
		rag_ready = False
	app = ApplicationBuilder().token(config["telegram_token"]).build()

	app.add_handler(CommandHandler("start", start))
	app.add_handler(CommandHandler("help", help_cmd))
	app.add_handler(CommandHandler("program", set_program))
	app.add_handler(CommandHandler("refresh", do_refresh))
	app.add_handler(CommandHandler("recommend", do_recommend))
	app.add_handler(CommandHandler("reindex", do_reindex))
	app.add_handler(CommandHandler("reccomend", do_recommend))
	app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, reply_qa))
	app.add_handler(MessageHandler(filters.COMMAND, unknown_command))

	app.run_polling()


if __name__ == "__main__":
	main()
