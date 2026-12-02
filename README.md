# Government Schemes RAG Chatbot

A Retrieval-Augmented Generation (RAG) conversational assistant built with Flask, LangChain, Groq, Hugging Face embeddings, and FAISS. It answers user questions grounded in official government scheme PDF documents stored in `static/government_schemes/`, providing conversational memory, source citations, and an explainable confidence score.

---

## Architecture & How It Works

```text
                        +-------------------------------------+
                        |  static/government_schemes/*.pdf    | (Scheme PDFs)
                        +------------------+------------------+
                                           |
                                           v
                        +-------------------------------------+
                        |   pypdf (PdfReader) Page Extractor  |
                        +------------------+------------------+
                                           |
                                           v
                        +-------------------------------------+
                        |  RecursiveCharacterTextSplitter     |
                        |  (chunk_size=1000, overlap=200)     |
                        +------------------+------------------+
                                           |
                   +-----------------------+-----------------------+
                   |                                               |
                   v                                               v
      +-------------------------+                     +-------------------------+
      |  HuggingFace Embeddings |                     |   Flask Web UI (/chat)  |
      |  (all-MiniLM-L6-v2)     |                     +------------+------------+
                   |                                               |
                   v                                               v
      +-------------------------+                     +-------------------------+
      |    FAISS Vector Store   | <-----------------> |   Groq ChatGroq LLM     |
      |      (faiss_index/)     |      Retrieval      | (openai/gpt-oss-120b)   |
      +-------------------------+                     +-------------------------+
```

1. **PDF Ingestion:** `app.py` scans `static/government_schemes/` for `.pdf` files and extracts text page-by-page using `pypdf.PdfReader`, attaching `source`, `title`, and `page` metadata while skipping empty pages.
2. **Chunking & Embeddings:** Extracted pages are split into 1,000-character chunks (with 200-character overlap) via `RecursiveCharacterTextSplitter` and embedded into 384-dimensional vectors using `sentence-transformers/all-MiniLM-L6-v2`.
3. **FAISS Indexing & Fingerprint Caching:** Vectors are stored locally in `faiss_index/`. A SHA-256 fingerprint of the PDF filenames, sizes, and modification times is saved in `faiss_index/metadata.json` so the index is built automatically on first run and only rebuilt when PDFs are added or modified.
4. **Conversational RAG Chain:** A history-aware query rewriter reformulates follow-up questions using chat history, fetches the top 4 matching chunks (`k=4`) from FAISS, and generates concise answers using Groq (`openai/gpt-oss-120b`) with source citations and vector-similarity confidence estimates.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Web Framework** | [Flask](https://flask.palletsprojects.com/) (Python) |
| **PDF Processing** | [pypdf](https://pypdf.readthedocs.io/) (`PdfReader`) |
| **Orchestration** | [LangChain](https://www.langchain.com/) (`langchain`, `langchain-community`, `langchain-classic`) |
| **LLM Inference** | [Groq](https://groq.com/) (`ChatGroq` with `openai/gpt-oss-120b`) |
| **Embeddings** | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` |
| **Vector Store** | [FAISS](https://github.com/facebookresearch/faiss) (`faiss-cpu`) |
| **Config Management** | `python-dotenv` |

---

## Project Structure

```text
├── app.py                        # Main Flask web application and RAG pipeline
├── prompts.py                    # System prompts for QA and query contextualization
├── requirements.txt              # Project Python dependencies
├── .env.example                  # Template for environment variables
├── .gitignore                    # Git ignore rules
├── static/
│   └── government_schemes/       # Public government scheme PDF documents (included)
└── templates/
    ├── home.html                 # Landing page
    ├── chat.html                 # Interactive chat interface
    └── index.html                # Alternative query page
```

---

## Getting Started

### 1. Prerequisites

- Python 3.10+
- A [Groq Cloud API Key](https://console.groq.com/keys)

### 2. Clone the Repository

```bash
git clone https://github.com/Supriya-m-cmd/government-schemes-rag-chatbot.git
cd government-schemes-rag-chatbot
```

### 3. Set Up Virtual Environment

On Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Copy the example environment file:
```bash
cp .env.example .env
```
*(On Windows PowerShell, use `Copy-Item .env.example .env`)*

Open `.env` and add your Groq API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 6. Run the Application

The 9 public government scheme PDFs are already included in `static/government_schemes/`. When you start the server, the FAISS vector index (`faiss_index/`) is built automatically on first run:

```bash
python app.py
```

Open your browser and navigate to:
```text
http://localhost:5000
```

> [!NOTE]
> If you are using the free Groq API tier, sending multiple questions in rapid succession can trigger a `429` tokens-per-minute (TPM) rate-limit error. If that happens, wait a few seconds before sending the next question.
