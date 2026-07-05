# PDF RAG + RAGAS Evaluation App

This project creates a complete Retrieval-Augmented Generation pipeline:

1. Upload a PDF.
2. Extract page-level Markdown using LangChain's `PyMuPDF4LLMLoader`.
3. Split documents into 1000-character parents and 200-character children using `RecursiveCharacterTextSplitter`.
4. Store child embeddings in persistent Chroma and parent documents in an in-memory document store.
5. Ask questions from the indexed PDF.
6. Upload an Excel evaluation dataset containing questions and reference answers.
7. Generate RAG answers, retrieve top-k chunks, run RAGAS metrics, and export results to Excel.

RAGAS metrics included:

- Faithfulness
- Context Precision
- Context Recall
- Answer Relevancy

The output Excel contains:

- question
- reference answer
- generated answer
- retrieved chunks
- retrieved chunk metadata
- faithfulness
- context precision
- context recall
- answer relevancy

## Project Structure

```text
rag_ragas_app/
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── main.py
│   └── rag_pipeline.py
├── frontend/
│   ├── index.html
│   ├── package.json
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       └── styles.css
├── requirements.txt
├── .env.example
└── README.md
```

## Backend Setup

At project root:

```bash
pip install -r requirements.txt
```

Create `.env` from `.env.example`:

```bash
cp .env.example .env
```

On Windows PowerShell, create it manually or run:

```powershell
copy .env.example .env
```

Edit `.env` and add your OpenAI API key:

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=rag-ragas-app
CHROMA_DIR=./storage/chroma
UPLOAD_DIR=./storage/uploads
RESULTS_DIR=./storage/results
COLLECTION_NAME=pdf_rag_collection
```

Run backend:

```bash
uvicorn backend.main:app --reload
```

Backend will run at:

```text
http://localhost:8000
```

## Frontend Setup

At project root/frontend:

```bash
npm install
npm run dev
```

Frontend will usually run at:

```text
http://localhost:5173
```

## Excel Evaluation Dataset Format

Your Excel file must contain a question column and a reference answer column.

Required question column:

```text
question
```

Accepted reference answer column names:

```text
reference_answer
reference
ground_truth
ground_truths
answer
```

Example:

| question | reference_answer |
|---|---|
| What is the main objective of the document? | The main objective is ... |
| Which method was used? | The method used was ... |

## API Endpoints

### 1. Ingest PDF

```http
POST /ingest-pdf
```

Form data:

- `file`: PDF file

The pipeline uses fixed 1000-character parent chunks and 200-character child chunks.

### 2. Ask Question

```http
POST /ask
```

JSON body:

```json
{
  "question": "What is this document about?",
  "top_k": 4
}
```

### 3. Run RAGAS Evaluation

```http
POST /evaluate
```

Form data:

- `file`: Excel file
- `top_k`: optional, default 4

### 4. Download Result Excel

```http
GET /download/{filename}
```

## Notes

- Chroma child vectors are stored under `storage/chroma`; parent documents are held in memory and must be re-ingested after a backend restart.
- Evaluation can take time because RAGAS uses LLM calls for metric scoring.
- For best results, ingest the PDF before running evaluation.
- The system uses OpenAI both for embeddings and answer generation.

## Troubleshooting: `No module named langchain_community.chat_models.vertexai`

This happens when the installed `ragas` and `langchain-community` packages are out of sync. Use a clean environment and reinstall the pinned versions:

```bash
pip uninstall -y ragas langchain langchain-community langchain-openai langchain-chroma langchain-google-vertexai
pip install -r requirements.txt
```

If you still see the same error, run:

```bash
pip install --upgrade --force-reinstall ragas==0.2.10 langchain-community==0.3.13 langchain==0.3.13 langchain-openai==0.2.14 langchain-chroma==0.1.4 langchain-google-vertexai==2.0.9
```


## Note: RAGAS without VertexAI import error

This version does not call `from ragas import evaluate` or `ragas.evaluate()`.
Instead, `backend/rag_pipeline.py` runs the RAGAS metric classes directly with:

- `Faithfulness`
- `LLMContextPrecisionWithReference` when available, otherwise `LLMContextPrecisionWithoutReference`
- `LLMContextRecall`
- `ResponseRelevancy`

It also includes a small compatibility stub for `langchain_community.chat_models.vertexai.ChatVertexAI` so old RAGAS versions do not fail during import when you are using newer `langchain-community`. VertexAI is not used or instantiated by this project.

If your environment already has older pinned LangChain packages, reinstall with:

```bash
pip uninstall -y ragas langchain langchain-community langchain-openai langchain-chroma langchain-text-splitters
pip install -r requirements.txt
```
