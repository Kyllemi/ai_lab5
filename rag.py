"""
Лабораторна робота №5. Проста RAG-система.

Ланцюжок: документи -> chunks -> embeddings -> векторне сховище
          -> запит -> пошук -> контекст -> LLM -> відповідь.

Використовує lab3.py (функція ask і клієнт Gemini) та ключ GEMINI_API_KEY з .env.
"""
import glob
import json
import os
import re

import numpy as np
from google.genai import types

from lab3 import MODEL_NAME, ask, get_client, to_table_cell

DOCS_DIR = "docs"
STORE_PREFIX = "vector_store"          # створить vector_store.npy та vector_store.json
EMBED_MODELS = ["gemini-embedding-001", "text-embedding-004"]
MAX_CHUNK_CHARS = 500
BATCH_SIZE = 50

_working_embed_model = None


def load_documents(folder=DOCS_DIR):
    """Читає документи TXT (а також PDF/DOCX, якщо встановлено pypdf / python-docx)."""
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        name = os.path.basename(path)
        ext = os.path.splitext(name)[1].lower()
        text = ""
        try:
            if ext == ".txt":
                with open(path, encoding="utf-8") as f:
                    text = f.read()
            elif ext == ".pdf":
                from pypdf import PdfReader
                text = "\n\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
            elif ext == ".docx":
                from docx import Document
                text = "\n\n".join(p.text for p in Document(path).paragraphs)
        except Exception as e:
            print(f"[УВАГА] Не вдалося прочитати {name}: {e}")
            continue
        if text.strip():
            docs.append({"name": name, "text": text.strip()})
    return docs


def split_into_chunks(text, max_chars=MAX_CHUNK_CHARS):
    """Ділить текст на фрагменти по абзацах, не довші за max_chars (довгі абзаци - по реченнях)."""
    pieces = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        if len(para) <= max_chars:
            pieces.append(para)
        else:
            current = ""
            for sent in re.split(r"(?<=[.!?])\s+", para):
                if current and len(current) + len(sent) + 1 > max_chars:
                    pieces.append(current)
                    current = sent
                else:
                    current = (current + " " + sent).strip()
            if current:
                pieces.append(current)

    chunks, buf = [], ""
    for p in pieces:
        if len(buf) + len(p) + 1 <= max_chars and (len(buf) < 80 or len(p) < 80):
            buf = (buf + " " + p).strip()
        else:
            if buf:
                chunks.append(buf)
            buf = p
    if buf:
        chunks.append(buf)
    return chunks


def build_chunks(docs, max_chars=MAX_CHUNK_CHARS):
    """Повертає список chunk-ів із джерелом: chunk_01 -> document.txt"""
    result = []
    for doc in docs:
        for i, text in enumerate(split_into_chunks(doc["text"], max_chars), start=1):
            result.append({
                "id": f"chunk_{len(result) + 1:02d}",
                "doc": doc["name"],
                "num_in_doc": i,
                "text": text,
            })
    return result


def embed_texts(texts, task_type="RETRIEVAL_DOCUMENT"):
    """Embeddings для списку текстів. Повертає numpy-масив (N, розмірність), нормалізований."""
    global _working_embed_model
    client = get_client()
    if client is None:
        raise RuntimeError("API-ключ не налаштовано у файлі .env (GEMINI_API_KEY)")

    models = [_working_embed_model] if _working_embed_model else EMBED_MODELS
    last_error = None
    for model in models:
        try:
            vectors = []
            for i in range(0, len(texts), BATCH_SIZE):
                batch = texts[i:i + BATCH_SIZE]
                try:
                    resp = client.models.embed_content(
                        model=model, contents=batch,
                        config=types.EmbedContentConfig(task_type=task_type),
                    )
                except Exception:
                    resp = client.models.embed_content(model=model, contents=batch)
                vectors.extend(e.values for e in resp.embeddings)
            arr = np.array(vectors, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            _working_embed_model = model
            return arr / np.where(norms == 0, 1, norms)
        except Exception as e:
            last_error = e
    raise RuntimeError(f"Не вдалося створити embeddings: {last_error}")


def current_embed_model():
    return _working_embed_model or EMBED_MODELS[0]


class VectorStore:
    """Просте векторне сховище: вектори (numpy) + текст + джерело. Пошук за косинусною схожістю."""

    def __init__(self, chunks, vectors):
        self.chunks = chunks
        self.vectors = vectors

    def save(self, prefix=STORE_PREFIX):
        np.save(prefix + ".npy", self.vectors)
        with open(prefix + ".json", "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, prefix=STORE_PREFIX):
        if not (os.path.exists(prefix + ".npy") and os.path.exists(prefix + ".json")):
            return None
        with open(prefix + ".json", encoding="utf-8") as f:
            chunks = json.load(f)
        return cls(chunks, np.load(prefix + ".npy"))

    def search(self, query_vector, k=3):
        scores = self.vectors @ query_vector         
        order = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in order]


def build_store(docs=None, save=True):
    docs = docs if docs is not None else load_documents()
    if not docs:
        raise RuntimeError(f"У папці '{DOCS_DIR}' немає документів")
    chunks = build_chunks(docs)
    vectors = embed_texts([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    store = VectorStore(chunks, vectors)
    if save:
        store.save()
    return store


def retrieve(store, question, k=3):
    qv = embed_texts([question], "RETRIEVAL_QUERY")[0]
    return store.search(qv, k)


PROMPT_TEMPLATE = """Використовуючи наведений контекст, дай відповідь
на запитання користувача.

Контекст:
{retrieved_context}

Запитання:
{question}

Якщо відповіді на запитання немає в контексті,
повідом про це."""


def build_context(hits):
    return "\n\n".join(f"[{h['id']} | {h['doc']}] {h['text']}" for h in hits)


def answer_with_rag(question, hits):
    prompt = PROMPT_TEMPLATE.format(retrieved_context=build_context(hits), question=question)
    return ask(prompt)


def answer_without_rag(question):
    return ask(question)


TEST_QUESTIONS = [
    ("Що таке нейронна мережа?", "02_neural_networks.txt"),
    ("Які є способи боротьби з перенавчанням?", "01_machine_learning.txt"),
    ("Що таке галюцинація мовної моделі?", "03_llm_and_nlp.txt"),
    ("У чому різниця між zero-shot і few-shot prompting?", "04_prompt_engineering.txt"),
    ("Скільки балів потрібно для допуску до заліку?", "05_course_info.txt"),
]
OUT_OF_BASE_QUESTION = "Яка архітектура лежить в основі моделі AlphaFold?"
COMPARE_QUESTION = "Скільки лабораторних робіт у курсі «Основи штучного інтелекту» і як вони оцінюються?"

REFUSAL_MARKERS = ["немає", "не містить", "відсутн", "не згаду", "не вказан", "не знайд", "не наведен", "не надано"]


def looks_like_refusal(text):
    t = text.lower()
    return any(m in t for m in REFUSAL_MARKERS)


def run_all_tests(store, questions=None, out_question=OUT_OF_BASE_QUESTION,
                  compare_question=COMPARE_QUESTION, k=3, progress=None):
    questions = questions or TEST_QUESTIONS

    def tick(msg):
        if progress:
            progress(msg)

    tests = []
    for n, (q, expected) in enumerate(questions, start=1):
        tick(f"Запит {n}/{len(questions)}: {q}")
        hits = retrieve(store, q, k)
        tests.append({"n": n, "question": q, "expected": expected, "hits": hits,
                      "answer": answer_with_rag(q, hits)})

    tick("Запитання поза базою")
    hits = retrieve(store, out_question, k)
    out = {"question": out_question, "hits": hits, "answer": answer_with_rag(out_question, hits)}

    tick("Порівняння без RAG і з RAG")
    hits = retrieve(store, compare_question, k)
    compare = {"question": compare_question, "hits": hits,
               "no_rag": answer_without_rag(compare_question),
               "rag": answer_with_rag(compare_question, hits)}
    return {"tests": tests, "out": out, "compare": compare, "k": k}


def _cell(text):
    return to_table_cell(text)


def _hits_cell(hits, limit=220):
    parts = []
    for h in hits:
        t = h["text"] if len(h["text"]) <= limit else h["text"][:limit].rstrip() + "…"
        parts.append(f"[{h['id']}, схожість {h['score']:.2f}] {t}")
    return "\n\n".join(parts)


def _sources_cell(hits):
    return "\n".join(f"{h['id']} → {h['doc']}" for h in hits)


ANSWERS = [
    ("Що таке RAG?",
     "Retrieval-Augmented Generation — підхід, за якого мовна модель перед відповіддю отримує релевантну інформацію із зовнішнього джерела (бази документів) і формує відповідь на її основі."),
    ("Для чого використовується RAG?",
     "Щоб модель відповідала за актуальними або приватними даними, яких немає в її навчальній вибірці, зменшити кількість вигаданих відповідей і мати змогу вказати джерело інформації."),
    ("Що таке embedding?",
     "Числове представлення тексту у вигляді вектора, у якому близькі за змістом тексти мають близькі вектори."),
    ("Для чого текст перетворюється на embedding?",
     "Щоб порівнювати тексти за змістом, а не за збігом слів: запит і фрагменти документів можна зіставити за відстанню між векторами (наприклад, за косинусною схожістю)."),
    ("Що таке vector store?",
     "Сховище, у якому зберігаються embedding-вектори фрагментів разом з їхнім текстом і джерелом та яке вміє швидко знаходити найближчі вектори до запиту (Chroma, FAISS тощо)."),
    ("Що таке retrieval?",
     "Пошук у базі документів фрагментів, найбільш релевантних до запиту користувача: запит перетворюється на embedding і порівнюється з векторами у сховищі."),
    ("Що таке chunking?",
     "Розбиття документів на невеликі фрагменти (chunks) певного розміру, кожен з яких отримує власний embedding."),
    ("Навіщо документи розділяють на chunks?",
     "Щоб знаходити саме потрібний фрагмент, а не весь документ, точніше зіставляти зміст із запитом і вкладатися в обмежене контекстне вікно моделі."),
    ("Яку роль відіграє LLM у RAG-системі?",
     "LLM отримує знайдені фрагменти як контекст і формує зв'язну відповідь на запитання користувача на їх основі, а також може повідомити, що в контексті немає відповіді."),
    ("Чим RAG відрізняється від звичайного запиту до LLM?",
     "У звичайному запиті модель спирається лише на знання, здобуті під час навчання. У RAG до запиту додається знайдений контекст із зовнішньої бази, тому відповідь спирається на конкретні документи."),
    ("Які переваги RAG?",
     "Актуальність і можливість працювати з власними даними без перенавчання моделі, менше галюцинацій, можливість показати джерела, простіше оновлювати знання (достатньо змінити документи)."),
    ("Які обмеження має RAG?",
     "Якість залежить від retrieval і розбиття на chunks, можливий пошук нерелевантних фрагментів, обмежене контекстне вікно, додаткові витрати часу й ресурсів, а якість відповіді залежить від якості документів."),
    ("Чому RAG може повертати неправильну відповідь?",
     "Через нерелевантні або неповні знайдені фрагменти, невдале розбиття на chunks, помилки в самих документах, а також через те, що модель може проігнорувати контекст або неправильно його інтерпретувати."),
    ("Що відбувається, якщо необхідної інформації немає у векторному сховищі?",
     "Пошук все одно поверне найближчі (але нерелевантні) фрагменти. Якщо в prompt вимагається відповідати лише за контекстом, модель має повідомити про відсутність інформації; без такої вимоги вона може вигадати відповідь."),
    ("Чим RAG відрізняється від Fine-tuning?",
     "Fine-tuning змінює ваги моделі шляхом додаткового навчання, що дорожче й складніше оновлювати. RAG не змінює модель, а підставляє потрібні знання в запит, тому дані легко оновлювати, а джерела можна показати."),
]


def build_report(results, store, docs):
    k = results["k"]
    n_chunks = len(store.chunks)
    dim = store.vectors.shape[1]
    L = []
    a = L.append

    a("# Лабораторна робота № 5")
    a("## Тема: Побудова простої RAG-системи\n")
    a("### 1. Мета роботи")
    a("Ознайомитися з принципом роботи Retrieval-Augmented Generation (RAG); навчитися використовувати "
      "зовнішню базу документів для пошуку інформації та формування відповідей великою мовною моделлю; "
      "набути практичних навичок роботи з embeddings, векторним сховищем та пошуком релевантних фрагментів тексту.\n")

    a("## 2. Короткі теоретичні відомості")
    a("**RAG (Retrieval-Augmented Generation)** — підхід, за якого мовна модель отримує додаткову інформацію із "
      "зовнішнього джерела перед формуванням відповіді.\n")
    a("- **Embedding** — числове представлення тексту у вигляді вектора, яке дозволяє порівнювати тексти за змістом.")
    a("- **Vector Store** — сховище, у якому зберігаються embedding-вектори, тексти фрагментів і джерела.")
    a("- **Retrieval** — пошук у базі документів фрагментів, найбільш релевантних до запиту користувача.\n")

    a("## 3. Опис набору документів")
    a(f"Використано {len(docs)} текстових документів (TXT) на тему «Основи штучного інтелекту», "
      f"розбитих на {n_chunks} фрагментів (максимальний розмір chunk — {MAX_CHUNK_CHARS} символів).\n")
    a("| Документ | Зміст | Кількість chunks |")
    a("|---|---|---|")
    topics = {
        "01_machine_learning.txt": "Машинне навчання, підходи, перенавчання",
        "02_neural_networks.txt": "Нейронні мережі, навчання, глибоке навчання",
        "03_llm_and_nlp.txt": "NLP, великі мовні моделі, галюцинації",
        "04_prompt_engineering.txt": "Prompt Engineering, zero-shot, few-shot, системна роль",
        "05_course_info.txt": "Навчальна програма курсу (оцінювання, допуск до заліку)",
    }
    for d in docs:
        cnt = sum(1 for c in store.chunks if c["doc"] == d["name"])
        a(f"| {d['name']} | {topics.get(d['name'], '-')} | {cnt} |")
    a("\nСтруктура (джерело кожного фрагмента зберігається):\n")
    a("```text")
    for d in docs:
        a(d["name"])
        for c in [c for c in store.chunks if c["doc"] == d["name"]]:
            a(f"  └── {c['id']}  (chunk {c['num_in_doc']})")
    a("```\n")

    a("## 4. Опис використаних інструментів")
    a("| Інструмент | Призначення |")
    a("|---|---|")
    a("| Python | мова програмування |")
    a(f"| Gemini API (`google-genai`) | генерація відповідей, модель `{MODEL_NAME}` |")
    a(f"| Embedding-модель Gemini | створення embeddings, модель `{current_embed_model()}` (розмірність вектора {dim}) |")
    a("| NumPy | векторне сховище: вектори в `vector_store.npy`, тексти й джерела в `vector_store.json`, "
      "пошук за косинусною схожістю |")
    a("| Streamlit | веб-інтерфейс програми |\n")

    a("## 5. Схема роботи системи")
    a("```text")
    a("Документи (docs/*.txt)")
    a("   ↓")
    a("Розбиття на chunks (за абзацами, ≤ 500 символів)")
    a("   ↓")
    a("Embeddings (Gemini embedding model)")
    a("   ↓")
    a("Векторне сховище (vector_store.npy + vector_store.json)")
    a("   ↓")
    a("Запит користувача → embedding запиту")
    a("   ↓")
    a(f"Пошук релевантних фрагментів (косинусна схожість, top-{k})")
    a("   ↓")
    a("Контекст (знайдені chunks) + запитання → prompt")
    a("   ↓")
    a("LLM (Gemini)")
    a("   ↓")
    a("Відповідь")
    a("```\n")

    a("## 6. Програмний код")
    a("Система реалізована у двох файлах:\n")
    a("- `rag.py` — логіка RAG: `load_documents` і `build_chunks` (розбиття на фрагменти), `embed_texts` "
      "(embeddings), клас `VectorStore` (збереження та пошук), `retrieve` (пошук релевантних фрагментів), "
      "`answer_with_rag` і `answer_without_rag` (відповіді LLM), `run_all_tests` і `build_report` (тестування та звіт);")
    a("- `app_rag.py` — веб-інтерфейс Streamlit з вкладками для кожного етапу.\n")
    a("Prompt для генерації відповіді з контекстом:\n")
    a("```text")
    a(PROMPT_TEMPLATE)
    a("```\n")

    a("## 7. Приклади запитів та результатів\n")
    a("| № | Запит | Знайдений фрагмент | Джерело | Відповідь LLM |")
    a("|---|---|---|---|---|")
    for t in results["tests"]:
        a(f"| {t['n']} | {_cell(t['question'])} | {_cell(_hits_cell(t['hits']))} | "
          f"{_cell(_sources_cell(t['hits']))} | {_cell(t['answer'])} |")
    a("")

    a("## 8. Аналіз роботи retrieval\n")
    a("| № | Запит | Очікуване джерело | Найближчий фрагмент (джерело) | Схожість top-1 | Очікуване джерело серед знайдених |")
    a("|---|---|---|---|---|---|")
    found = 0
    top1_ok = 0
    for t in results["tests"]:
        docs_found = [h["doc"] for h in t["hits"]]
        ok = t["expected"] in docs_found
        found += ok
        top1_ok += docs_found[0] == t["expected"]
        a(f"| {t['n']} | {_cell(t['question'])} | {t['expected']} | {t['hits'][0]['id']} ({t['hits'][0]['doc']}) | "
          f"{t['hits'][0]['score']:.2f} | {'так' if ok else 'ні'} |")
    total = len(results["tests"])
    a(f"\nОчікуваний документ знайдено серед top-{k} фрагментів у {found} із {total} запитів, "
      f"а на першому місці — у {top1_ok} із {total}. Пошук працює за змістом, а не за збігом слів: "
      "запит перетворюється на вектор і порівнюється з векторами фрагментів за косинусною схожістю. "
      "Чим вища схожість, тим ближчий зміст фрагмента до запиту. Якість пошуку залежить від розбиття "
      "на chunks, кількості знайдених фрагментів (top-k) і якості embedding-моделі.\n")

    o = results["out"]
    a("## 9. Запит, відповіді на який немає в базі\n")
    a(f"**Запит:** {o['question']}\n")
    a("**Знайдені (найближчі, але нерелевантні) фрагменти:**\n")
    for h in o["hits"]:
        a(f"- {h['id']} ({h['doc']}), схожість {h['score']:.2f}: {h['text'][:160]}…")
    a(f"\n**Відповідь LLM:**\n\n{o['answer']}\n")
    if looks_like_refusal(o["answer"]):
        verdict = ("Модель не вигадувала відповідь і повідомила, що необхідної інформації в наданому контексті немає. "
                   "Це правильна поведінка, яку забезпечила вказівка в prompt відповідати лише за контекстом.")
    else:
        verdict = ("У відповіді немає явного повідомлення про відсутність інформації в контексті: модель могла "
                   "відповісти зі своїх загальних знань або вигадати деталі. Це приклад ризику RAG, коли пошук "
                   "повертає найближчі, але нерелевантні фрагменти.")
    a(f"**Аналіз:** Пошук завжди повертає найближчі фрагменти, навіть якщо вони не стосуються запитання "
      f"(тут найвища схожість лише {o['hits'][0]['score']:.2f}). {verdict} Тому важливо перевіряти знайдений "
      "контекст: контролювати поріг схожості та вимагати від моделі повідомляти про відсутність відповіді.\n")

    c = results["compare"]
    a("## 10. Порівняння LLM без RAG та з RAG\n")
    a(f"**Запитання:** {c['question']}\n")
    a("| Критерій | Без RAG | З RAG |")
    a("|---|---|---|")
    a(f"| Відповідь LLM | {_cell(c['no_rag'])} | {_cell(c['rag'])} |")
    a(f"| Джерела | немає | {_cell(_sources_cell(c['hits']))} |")
    a("\nВ документі `05_course_info.txt` містяться відомості про конкретний курс, яких немає в загальних "
      "знаннях моделі. Без RAG модель не може знати ці дані, тому або повідомляє, що не має інформації, або "
      "дає загальну (можливо вигадану) відповідь. З RAG відповідь спирається на знайдені документи, тому точніша, "
      "повніша, відповідає наданим джерелам і містить посилання на них.\n")

    a("## 11. Висновки\n")
    a("У ході роботи створено простий прототип RAG-системи: документи розбито на фрагменти, для кожного створено "
      "embedding, вектори збережено у векторному сховищі, а за запитом користувача знаходяться найближчі "
      "фрагменти, які передаються мовній моделі як контекст. Система правильно знаходила потрібні документи за "
      "змістом запиту. Порівняння показало, що RAG дозволяє моделі відповідати на запитання за власними даними, "
      "яких вона не знає, і вказувати джерела. Водночас пошук завжди повертає якісь фрагменти, навіть коли "
      "відповіді в базі немає, тому потрібно перевіряти знайдений контекст і вимагати від моделі відповідати лише "
      "за ним. Якість RAG залежить від розбиття на chunks, embedding-моделі та якості документів.\n")

    a("## Відповіді на контрольні запитання\n")
    for i, (q, ans) in enumerate(ANSWERS, start=1):
        a(f"{i}. **{q}**")
        a(f"   *Відповідь:* {ans}\n")
    return "\n".join(L)
