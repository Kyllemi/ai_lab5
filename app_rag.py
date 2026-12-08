import streamlit as st

import rag

st.set_page_config(page_title="Лабораторна №5 — RAG", layout="wide")
st.title("Лабораторна робота №5: Проста RAG-система")

# ---- стан програми (живе, доки відкрита сторінка) ----
if "store" not in st.session_state:
    st.session_state.store = rag.VectorStore.load()   # якщо індекс уже збережено на диску
if "results" not in st.session_state:
    st.session_state.results = None

docs = rag.load_documents()
chunks_preview = rag.build_chunks(docs) if docs else []

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1-2. Документи і chunks",
    "3-4. Embeddings і сховище",
    "5. Пошук",
    "6. Відповідь LLM (RAG)",
    "7-8. Тести і звіт",
])

# ------------------------------------------------------------------ 1-2
with tab1:
    st.header("Документи та розбиття на chunks")
    if not docs:
        st.error(f"У папці «{rag.DOCS_DIR}» немає документів (TXT, PDF або DOCX).")
    else:
        st.write(f"Документів: **{len(docs)}**, фрагментів (chunks): **{len(chunks_preview)}** "
                 f"(до {rag.MAX_CHUNK_CHARS} символів кожен).")
        for d in docs:
            own = [c for c in chunks_preview if c["doc"] == d["name"]]
            with st.expander(f"{d['name']} — {len(own)} chunks"):
                for c in own:
                    st.markdown(f"**{c['id']} → {c['doc']}**")
                    st.write(c["text"])
        st.subheader("Джерело кожного фрагмента")
        st.code("\n".join(f"{c['id']} → {c['doc']}" for c in chunks_preview))

# ------------------------------------------------------------------ 3-4
with tab2:
    st.header("Embeddings та векторне сховище")
    st.write("Кнопка створює embedding для кожного chunk і зберігає їх разом із текстом і джерелом "
             "у файлах `vector_store.npy` та `vector_store.json`.")
    if st.button("Створити embeddings і зберегти сховище", key="build"):
        try:
            with st.spinner("Створюю embeddings..."):
                st.session_state.store = rag.build_store(docs)
            st.success("Сховище створено та збережено.")
        except Exception as e:
            st.error(f"Помилка: {e}")

    store = st.session_state.store
    if store is not None:
        st.write(f"У сховищі: **{len(store.chunks)}** векторів, розмірність **{store.vectors.shape[1]}**, "
                 f"embedding-модель: `{rag.current_embed_model()}`.")
        st.subheader("Приклад: фрагмент і початок його вектора")
        st.write(f"**{store.chunks[0]['id']} → {store.chunks[0]['doc']}**")
        st.write(store.chunks[0]["text"])
        st.code("[" + ", ".join(f"{x:.3f}" for x in store.vectors[0][:8]) + ", ...]")
    else:
        st.info("Сховище ще не створено.")

# ------------------------------------------------------------------ 5
with tab3:
    st.header("Пошук релевантних фрагментів")
    if st.session_state.store is None:
        st.info("Спочатку створи сховище на вкладці «3-4».")
    else:
        q = st.text_input("Запит:", value="Що таке нейронна мережа?", key="search_q")
        k = st.slider("Скільки фрагментів повернути (top-k):", 1, 5, 3, key="search_k")
        if st.button("Знайти", key="search_btn"):
            try:
                with st.spinner("Шукаю..."):
                    st.session_state["search_hits"] = rag.retrieve(st.session_state.store, q, k)
            except Exception as e:
                st.error(f"Помилка: {e}")
        for h in st.session_state.get("search_hits", []):
            st.markdown(f"**{h['id']} → {h['doc']}** · схожість {h['score']:.3f}")
            st.write(h["text"])
            st.divider()

# ------------------------------------------------------------------ 6
with tab4:
    st.header("Відповідь LLM на основі знайденого контексту")
    if st.session_state.store is None:
        st.info("Спочатку створи сховище на вкладці «3-4».")
    else:
        q6 = st.text_input("Запитання:", value="Що таке перенавчання?", key="rag_q")
        k6 = st.slider("top-k:", 1, 5, 3, key="rag_k")
        if st.button("Отримати відповідь", key="rag_btn"):
            try:
                with st.spinner("Шукаю контекст і генерую відповідь..."):
                    hits = rag.retrieve(st.session_state.store, q6, k6)
                    answer = rag.answer_with_rag(q6, hits)
                st.session_state["rag_out"] = (hits, answer)
            except Exception as e:
                st.error(f"Помилка: {e}")
        if st.session_state.get("rag_out"):
            hits, answer = st.session_state["rag_out"]
            if answer.startswith("Помилка"):
                st.error(answer)
            else:
                st.subheader("Відповідь:")
                st.markdown(answer)
            with st.expander("Контекст, переданий моделі"):
                st.text(rag.build_context(hits))

# ------------------------------------------------------------------ 7-8
with tab5:
    st.header("Перевірка системи та формування звіту")
    st.write("Програма сама виконає всі тести: 5 запитань до бази, запитання поза базою та порівняння "
             "відповіді без RAG і з RAG. Після цього збере звіт `report_rag.md`.")

    lines = "\n".join(q for q, _ in rag.TEST_QUESTIONS)
    st.caption("Тестові запитання (можна змінити, по одному в рядок; потрібно не менше 5):")
    q_text = st.text_area("Запитання до бази", value=lines, height=140, key="t_questions")
    out_q = st.text_input("Запитання, відповіді на яке немає в базі", value=rag.OUT_OF_BASE_QUESTION, key="t_out")
    cmp_q = st.text_input("Запитання для порівняння без RAG / з RAG", value=rag.COMPARE_QUESTION, key="t_cmp")

    if st.session_state.store is None:
        st.info("Спочатку створи сховище на вкладці «3-4».")
    elif st.button("Запустити всі тести та сформувати звіт", key="run_all"):
        expected = dict(rag.TEST_QUESTIONS)
        questions = [(x.strip(), expected.get(x.strip(), "-")) for x in q_text.split("\n") if x.strip()]
        if len(questions) < 5:
            st.warning("Потрібно не менше 5 запитань.")
        else:
            try:
                status = st.empty()
                results = rag.run_all_tests(
                    st.session_state.store, questions, out_q, cmp_q, progress=lambda m: status.info(m))
                status.empty()
                report = rag.build_report(results, st.session_state.store, docs)
                with open("report_rag.md", "w", encoding="utf-8") as f:
                    f.write(report)
                st.session_state.results = results
                st.session_state["report_rag"] = report
                st.success("Готово: звіт збережено у файл report_rag.md")
            except Exception as e:
                st.error(f"Помилка: {e}")

    if st.session_state.results:
        res = st.session_state.results
        for t in res["tests"]:
            with st.expander(f"{t['n']}. {t['question']}"):
                st.markdown("**Знайдені фрагменти:**")
                for h in t["hits"]:
                    st.write(f"{h['id']} → {h['doc']} (схожість {h['score']:.2f}): {h['text']}")
                st.markdown("**Відповідь LLM:**")
                st.markdown(t["answer"])
        with st.expander("Запитання поза базою"):
            st.markdown(f"**{res['out']['question']}**")
            st.markdown(res["out"]["answer"])
        with st.expander("Без RAG і з RAG"):
            st.markdown(f"**{res['compare']['question']}**")
            c1, c2 = st.columns(2)
            c1.markdown("**Без RAG**")
            c1.markdown(res["compare"]["no_rag"])
            c2.markdown("**З RAG**")
            c2.markdown(res["compare"]["rag"])

    if st.session_state.get("report_rag"):
        st.download_button("⬇ Завантажити report_rag.md", data=st.session_state["report_rag"],
                           file_name="report_rag.md", mime="text/markdown")
