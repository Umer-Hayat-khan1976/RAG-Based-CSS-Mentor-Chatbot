# CSS Mentor Nexus
**Live app Link** : https://rag-based-css-mentor-chatbot-2026.streamlit.app/

**Your Document-Grounded CSS & PMS Preparation Assistant.**

A Retrieval-Augmented Generation (RAG) app that answers CSS / PMS preparation questions
**only from documents you upload**. No retrieved evidence, no factual answer.

Pipeline: upload -> 4 loaders (PDF, DOCX, TXT/MD, CSV) -> cleaning -> 800-char overlapping chunks
-> `all-MiniLM-L6-v2` embeddings -> persistent ChromaDB -> banned-word check -> top-k retrieval
-> relevance threshold -> LLM (Hugging Face by default) -> banned-word check -> cited answer.

---

## 1. Requirements
- Python 3.10 or 3.11 (3.12 also works)
- A free Hugging Face account and access token
- Internet on first run (downloads the ~90 MB embedding model once)

## 2. Install

```bash
cd css-mentor-nexus
python -m venv venv

# Windows (PowerShell)
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Get a Hugging Face token
1. huggingface.co -> **Settings -> Access Tokens -> Create new token**.
2. Choose **Fine-grained** and enable **Make calls to Inference Providers** (a Read token also works).
3. Copy the token (`hf_...`). It is shown only once.
4. Pick a model that lists an Inference Provider on its model page. Default: `Qwen/Qwen2.5-7B-Instruct`.
   Gated models (e.g. Llama) need you to accept their license first.

## 4. Configure
```bash
copy .env.example .env      # Windows
cp .env.example .env        # macOS / Linux
```
Open `.env` and set `LLM_API_KEY=hf_...`. Never commit `.env`.

| Variable | Meaning |
|---|---|
| `LLM_PROVIDER` | `huggingface` (default), `openai`, or `local` |
| `LLM_API_KEY` | Hugging Face token (not needed for `local`) |
| `LLM_MODEL` | Model id, e.g. `Qwen/Qwen2.5-7B-Instruct` |
| `LLM_BASE_URL` | Only for `local`, e.g. `http://localhost:11434/v1` (Ollama) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 800 / 120 (size is kept within 500-1000) |
| `TOP_K` | Chunks retrieved per question (default 5) |
| `SIMILARITY_THRESHOLD` | **Minimum** cosine similarity (0-1) a chunk needs. Similarity = 1 - ChromaDB cosine distance. Higher = stricter. |

Switching to a local model later only needs `.env` changes (`LLM_PROVIDER=local`, `LLM_BASE_URL=...`, `LLM_MODEL=...`).

## 5. Run
```bash
streamlit run app.py
```
Open http://localhost:8501.

## 6. First use (5 minutes)
1. **Upload Documents** -> drag in the files from `data/sample_documents/` -> **Ingest Knowledge Base**.
2. **Chat** -> ask e.g. *"What does the document say about compulsory subjects?"*
3. Expand **Retrieved context** under the answer to inspect the evidence.
4. **Knowledge Base** -> see the table, search, or remove one document.
5. Upload the same file again -> you get a duplicate warning and no new chunks.
6. Ask something unrelated (e.g. cooking) -> it is rejected and the LLM is not called.

## 7. Tests
```bash
pip install -r requirements-dev.txt
pytest -v
```
Tests use a small offline hashing embedder, so they run without downloads. One test checks the
real MiniLM model and is skipped automatically when it cannot be loaded.

## 8. Banned words
Edit `banned_words.txt` (one word or phrase per line, `#` for comments). Matching is
case-insensitive and whole-word. Changes are picked up without restarting.

## 9. Sample documents
`data/sample_documents/` holds one file per format. They are **illustrative and NOT verified**
against official sources, and their "Access date" lines are intentionally blank. Verify against
FPSC (https://www.fpsc.gov.pk) and the provincial commissions before relying on anything.
Regenerate them with `python scripts/generate_samples.py` (needs `requirements-dev.txt`).

## 10. Deploy on Streamlit Community Cloud
Push to GitHub (without `.env` and `data/chroma_db/`), create the app with `app.py` as the entry
file, and add secrets:
```toml
LLM_PROVIDER = "huggingface"
LLM_API_KEY = "hf_..."
LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
```
The cloud filesystem is ephemeral: the index can be wiped on restart, so re-upload documents.

## 11. Troubleshooting
| Problem | Fix |
|---|---|
| "LLM API key is missing" | Set `LLM_API_KEY` in `.env`, restart |
| "rejected the API key" | Token wrong, or lacks Inference Providers permission |
| "request was rejected ... LLM_MODEL" | Model not available via your providers; choose another |
| "rate limit or free credit reached" | Wait, or use a smaller model / another provider |
| Embedding model cannot load | Check internet on first run; `pip install sentence-transformers` |
| Scanned PDF not indexed | By design: it has no text layer and OCR is not enabled |
| Good questions get rejected | Lower `SIMILARITY_THRESHOLD` (e.g. 0.30) |
| Unrelated questions get answered | Raise `SIMILARITY_THRESHOLD` (e.g. 0.45) |
| Changed `EMBEDDING_MODEL` | Delete `data/chroma_db/` and `data/ingestion_registry.json`, re-ingest |

## 12. Project layout
```
app.py                 Streamlit UI            config.py   settings
loaders/               pdf, docx, text, csv    core/       chunking, embeddings, ChromaDB, retrieval, LLM, pipeline
security/              banned-word filter      prompts/    system_prompt.txt
styles/custom.css      design system           tests/      pytest suite
```

## 13. Known limitations
- No OCR: image-only PDFs are reported, not indexed.
- Answer quality depends on the LLM you choose; the app enforces grounding by prompt and by retrieval gating,
  but cannot mathematically guarantee a model never strays.
- Not a replacement for official FPSC / commission notifications.
