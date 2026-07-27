"""
app.py

Streamlit UI for the RAG pipeline: a simple chat-style interface where the
user types a question about Georgia relocation/job search, and the app
shows the RAG-generated answer plus which source chunks it was grounded in.

Supports a language toggle (English / Russian) that switches both the UI
text and the language the model is instructed to answer in.

Usage:
    streamlit run app.py
"""

import streamlit as st

from rag_pipeline import load_index, get_query_engine, answer_question

UI_TEXT = {
    "en": {
        "page_title": "Georgia Relocation RAG",
        "title": "🇬🇪 Georgia Relocation Assistant (RAG)",
        "caption": (
            "A local RAG system: the LLM answers only based on the loaded documents "
            "(visas, IP registration, trainee programs, vector databases, etc.), "
            "instead of its general knowledge — to avoid hallucination."
        ),
        "loading_spinner": "Loading model and index (once at startup)...",
        "chat_input": "Ask a question about relocation/work in Georgia...",
        "searching_spinner": "Searching documents and generating an answer...",
        "sources_label": "Sources",
        "sidebar_about_title": "About this project",
        "sidebar_about_text": (
            "This RAG system only searches for answers in 5 loaded documents about "
            "relocating and finding work in Georgia, instead of relying on the model's "
            "general knowledge, which can contain errors."
        ),
        "clear_button": "Clear chat history",
        "language_label": "Answer language",
    },
    "ru": {
        "page_title": "Georgia Relocation RAG",
        "title": "🇬🇪 Georgia Relocation Assistant (RAG)",
        "caption": (
            "Локальная RAG-система: LLM отвечает только на основе загруженных документов "
            "(визы, регистрация ИП, trainee-программы, векторные базы данных и т.д.), "
            "а не из общих знаний — чтобы избежать выдумок."
        ),
        "loading_spinner": "Загружаю модель и индекс (один раз при старте)...",
        "chat_input": "Задай вопрос о релокации/работе в Грузии...",
        "searching_spinner": "Ищу в документах и генерирую ответ...",
        "sources_label": "Источники",
        "sidebar_about_title": "О проекте",
        "sidebar_about_text": (
            "Эта RAG-система ищет ответы только в 5 загруженных документах о релокации "
            "и трудоустройстве в Грузии, вместо того чтобы полагаться на общие знания модели, "
            "которые могут содержать ошибки."
        ),
        "clear_button": "Очистить историю чата",
        "language_label": "Язык ответа",
    },
}

st.set_page_config(page_title="Georgia Relocation RAG", page_icon="🇬🇪", layout="centered")

if "language" not in st.session_state:
    st.session_state.language = "en"

with st.sidebar:
    language_choice = st.radio(
        "Answer language / Язык ответа",
        options=["en", "ru"],
        format_func=lambda code: "English" if code == "en" else "Русский",
        index=0 if st.session_state.language == "en" else 1,
        horizontal=True,
    )
    st.session_state.language = language_choice

t = UI_TEXT[st.session_state.language]

st.title(t["title"])
st.caption(t["caption"])


@st.cache_resource(show_spinner=t["loading_spinner"])
def get_index():
    return load_index()


try:
    index = get_index()
except RuntimeError as e:
    st.error(str(e))
    st.stop()

# Cheap to rebuild per language -- doesn't reload the model or vector store.
query_engine = get_query_engine(index, language=st.session_state.language)

if "history" not in st.session_state:
    st.session_state.history = []

question = st.chat_input(t["chat_input"])

for entry in st.session_state.history:
    with st.chat_message("user"):
        st.write(entry["question"])
    with st.chat_message("assistant"):
        st.write(entry["answer"])
        with st.expander(f"{t['sources_label']} ({len(entry['sources'])})"):
            for i, src in enumerate(entry["sources"], start=1):
                st.markdown(f"**[{i}] {src['file']}** (score: {src['score']})")
                st.caption(src["text"])

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner(t["searching_spinner"]):
            result = answer_question(question, query_engine)
        st.write(result["answer"])
        with st.expander(f"{t['sources_label']} ({len(result['sources'])})"):
            for i, src in enumerate(result["sources"], start=1):
                st.markdown(f"**[{i}] {src['file']}** (score: {src['score']})")
                st.caption(src["text"])

    st.session_state.history.append(result)

with st.sidebar:
    st.subheader(t["sidebar_about_title"])
    st.write(t["sidebar_about_text"])
    if st.button(t["clear_button"]):
        st.session_state.history = []
        st.rerun()