import os
import json
import time
import shutil
import hashlib
from pypdf import PdfReader
from dotenv import load_dotenv
from flask import Flask, render_template, request

from langchain_core.documents import Document as LCDocument
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from prompts import qa_system_prompt, contextualize_q_system_prompt


load_dotenv()


# Chat model using Groq
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


app = Flask(__name__)


chat_history = []
conversation_store = {}

PDF_DIR = os.path.join("static", "government_schemes")
FAISS_PATH = "faiss_index"

# Singleton instances created once at startup and reused across every request
embedding_model = None
vector_store = None


def get_embedding_model():
    """Create the HuggingFaceEmbeddings model once and reuse it across requests."""
    global embedding_model
    if embedding_model is None:
        embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embedding_model


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in conversation_store:
        conversation_store[session_id] = ChatMessageHistory()
    return conversation_store[session_id]


def get_document_loader():
    """Load PDFs from static/government_schemes/ using pypdf."""
    os.makedirs(PDF_DIR, exist_ok=True)
    documents = []
    pdf_count = 0
    for filename in sorted(os.listdir(PDF_DIR)):
        if filename.lower().endswith(".pdf"):
            full_path = os.path.join(PDF_DIR, filename)
            try:
                reader = PdfReader(full_path)
                pdf_count += 1
                for page_number, page in enumerate(reader.pages, start=1):
                    text = page.extract_text() or ""
                    if text.strip():
                        documents.append(
                            LCDocument(
                                page_content=text,
                                metadata={
                                    "source": filename,
                                    "title": filename,
                                    "page": page_number,
                                },
                            )
                        )
            except Exception as e:
                print(f"Error loading {full_path}: {e}")
    print(f"Loaded {len(documents)} pages from {pdf_count} PDFs")
    return documents


def get_text_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return text_splitter.split_documents(documents)


def _faiss_meta_path():
    return os.path.join(os.getcwd(), FAISS_PATH, "metadata.json")


def _current_docs_fingerprint():
    """Compute a SHA-256 fingerprint of all .pdf files under static/government_schemes/."""
    if not os.path.isdir(PDF_DIR):
        return ""

    fp = hashlib.sha256()
    pdf_files = [
        os.path.join(PDF_DIR, f)
        for f in sorted(os.listdir(PDF_DIR))
        if f.lower().endswith(".pdf")
    ]

    if not pdf_files:
        return ""

    for full_path in pdf_files:
        try:
            stat = os.stat(full_path)
            rel_path = os.path.relpath(full_path, PDF_DIR)
            fp.update(f"{rel_path}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))
        except OSError:
            pass
    return fp.hexdigest()


def get_embeddings():
    """Load or rebuild the FAISS index once at startup and reuse it across requests."""
    global vector_store
    if vector_store is not None:
        return vector_store

    index_path = os.path.join(os.getcwd(), FAISS_PATH)
    meta_path = _faiss_meta_path()
    current_fp = _current_docs_fingerprint()
    model = get_embedding_model()

    # If an index exists and fingerprint matches, load it once
    if os.path.isdir(index_path) and os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if saved.get("fingerprint") == current_fp and current_fp != "":
                print("Loading existing FAISS index (fingerprint match)")
                vector_store = FAISS.load_local(index_path, model, allow_dangerous_deserialization=True)
                return vector_store
        except Exception as e:
            print(f"Failed to load existing FAISS index: {e}")

    # Discover and load PDF files
    documents = get_document_loader()
    if not documents:
        print("No PDF documents found in static/government_schemes/ to index.")
        return None

    # Rebuild the index safely in a staging directory
    print("Creating / updating FAISS index – PDF documents changed")
    staging_path = index_path + "_staging"

    try:
        chunks = get_text_chunks(documents)
        if not chunks:
            print("No text chunks generated from documents.")
            return None

        # Build new index in memory
        new_db = FAISS.from_documents(chunks, model)

        if os.path.isdir(staging_path):
            shutil.rmtree(staging_path, ignore_errors=True)
        os.makedirs(staging_path, exist_ok=True)
        new_db.save_local(staging_path)

        with open(os.path.join(staging_path, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump({"fingerprint": current_fp}, f)

        if os.path.isdir(index_path):
            shutil.rmtree(index_path, ignore_errors=True)
        shutil.move(staging_path, index_path)

        print("FAISS index created/updated successfully.")
        vector_store = new_db
        return vector_store

    except Exception as e:
        print(f"Error rebuilding FAISS index: {e}")
        if os.path.isdir(staging_path):
            shutil.rmtree(staging_path, ignore_errors=True)
        raise e


def get_retriever():
    db = get_embeddings()
    if db is None:
        raise RuntimeError("FAISS index is not available. Please place scheme PDFs in static/government_schemes/.")
    return db.as_retriever(search_kwargs={"k": 4})


@app.route("/")
def index():
    return render_template("home.html")


def compute_confidence(query: str, retrieved_docs: list, answer_text: str, vector_store, docs_and_scores=None) -> dict:
    """Compute an explainable confidence estimate based on vector similarity scores."""
    if not retrieved_docs or vector_store is None:
        return {
            "score": None,
            "percent": None,
            "level": "Insufficient evidence",
            "explanation": "No relevant document chunks were retrieved from the government scheme PDFs."
        }

    try:
        if docs_and_scores is None:
            docs_and_scores = vector_store.similarity_search_with_score(query, k=min(4, len(retrieved_docs)))
        if not docs_and_scores:
            return {
                "score": None,
                "percent": None,
                "level": "Insufficient evidence",
                "explanation": "Could not retrieve similarity scores for the context chunks."
            }

        # For unit-normalized embeddings, cosine similarity = 1.0 - (L2_distance^2 / 2.0)
        similarities = []
        for _, distance in docs_and_scores:
            cos_sim = max(0.0, min(1.0, 1.0 - (float(distance) / 2.0)))
            similarities.append(cos_sim)

        top_sim = similarities[0]
        avg_sim = sum(similarities) / len(similarities)

        combined = (0.7 * top_sim) + (0.3 * avg_sim)
        pct = int(round(combined * 100))

        answer_lower = answer_text.lower()
        unsupported_markers = [
            "do not contain", "does not contain", "cannot find", "not mentioned",
            "no information", "not provided", "insufficient evidence", "do not provide"
        ]
        if any(marker in answer_lower for marker in unsupported_markers):
            return {
                "score": round(combined, 3),
                "percent": min(pct, 30),
                "level": "Low confidence (insufficient evidence in documents)",
                "explanation": "The language model indicated that the scraped documents do not contain sufficient information to answer this question."
            }

        if combined >= 0.70:
            level = "High confidence"
        elif combined >= 0.50:
            level = "Moderate confidence"
        else:
            level = "Low confidence"

        explanation = (
            f"Calculated from semantic vector similarity ({pct}%) between your question "
            f"and the top retrieved scraped chunks (top chunk: {int(round(top_sim*100))}%, "
            f"average: {int(round(avg_sim*100))}%). "
            "Note: This is an estimated retrieval similarity metric, not a calibrated statistical probability."
        )

        return {
            "score": round(combined, 3),
            "percent": pct,
            "level": level,
            "explanation": explanation
        }

    except Exception as e:
        print(f"Error computing confidence score: {e}")
        return {
            "score": None,
            "percent": None,
            "level": "Estimated from retrieval",
            "explanation": "Similarity score calculation encountered an error."
        }


@app.route("/chat", methods=["GET", "POST"])
def document_display():
    if request.method == "GET":
        return render_template("chat.html", chat_history=chat_history)

    question = request.form.get("question", "").strip()
    if not question:
        return render_template("chat.html", chat_history=chat_history)

    try:
        db = get_embeddings()
        retriever = get_retriever()
        k = retriever.search_kwargs.get("k", 4)
        session_history = get_session_history("session_default")
        history_messages = session_history.messages

        # 1. Question rewriting
        t0 = time.perf_counter()
        if history_messages:
            contextualize_q_prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", contextualize_q_system_prompt),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{input}")
                ]
            )
            rewrite_chain = contextualize_q_prompt | llm | StrOutputParser()
            standalone_question = rewrite_chain.invoke({
                "input": question,
                "chat_history": history_messages
            })
        else:
            standalone_question = question
        t_rewrite = time.perf_counter() - t0

        # 2. Retrieval (single similarity search with k=4; scores retained for confidence)
        t1 = time.perf_counter()
        docs_and_scores = db.similarity_search_with_score(standalone_question, k=k)
        retrieved_context = [doc for doc, _ in docs_and_scores]
        t_retrieval = time.perf_counter() - t1

        # 3. LLM answer
        t2 = time.perf_counter()
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", qa_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}")
            ]
        )
        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        answer_text = question_answer_chain.invoke({
            "input": question,
            "chat_history": history_messages,
            "context": retrieved_context
        })
        t_llm = time.perf_counter() - t2

        session_history.add_user_message(question)
        session_history.add_ai_message(answer_text)

        # Extract source metadata from retrieved document chunks
        sources_map = {}
        for doc in retrieved_context:
            raw_src = doc.metadata.get("source", "")
            fname = os.path.basename(raw_src) if raw_src else "Scheme PDF"
            sources_map[fname] = sources_map.get(fname, 0) + 1

        sources_list = []
        for fname, count in sources_map.items():
            label = f"{count} passage{'s' if count > 1 else ''}"
            sources_list.append({
                "filename": fname,
                "pages_label": label
            })

        # 4. Confidence calculation (reusing retrieval scores)
        t3 = time.perf_counter()
        confidence = compute_confidence(
            standalone_question,
            retrieved_context,
            answer_text,
            db,
            docs_and_scores=docs_and_scores
        )
        t_confidence = time.perf_counter() - t3

        t_total = t_rewrite + t_retrieval + t_llm + t_confidence
        print(
            f"[TIMING] model={llm.model_name} | "
            f"rewrite={t_rewrite:.3f}s | "
            f"retrieval={t_retrieval:.3f}s | "
            f"llm={t_llm:.3f}s | "
            f"confidence={t_confidence:.6f}s | "
            f"total={t_total:.3f}s"
        )

        chat_history.append(question)
        chat_history.append({
            "answer": answer_text,
            "sources": sources_list,
            "confidence": confidence
        })

    except Exception as e:
        print(f"Error processing chat request: {e}")
        chat_history.append(question)
        chat_history.append({
            "answer": f"An error occurred while generating a response ({type(e).__name__}). Please check the server logs or try again shortly.",
            "sources": [],
            "confidence": {
                "score": 0,
                "percent": 0,
                "level": "Error",
                "explanation": "No response could be generated due to an error."
            }
        })

    return render_template(
        "chat.html",
        chat_history=chat_history
    )


@app.errorhandler(500)
def internal_server_error(e):
    return render_template("chat.html", chat_history=chat_history), 500


if __name__ == "__main__":
    if os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        get_embeddings()
    app.run(debug=True)
