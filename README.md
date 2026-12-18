# Nexora AI - study desk

A Flask + Groq web app for students: summarize text, build exam study packs, ask questions about your own documents (with page citations), and practise with quizzes and flashcards.

## What you can do

| Tool | What it does |
|---|---|
| Summarize | Short, medium or detailed summaries in English, Tamil, Hindi, Telugu, Malayalam or Kannada |
| ExamFocus | Ranked key points, definitions, 2/5/10/13/16-mark practice questions, MCQs, revision checklist |
| Ask a document | Answers only from your document, with the passages used and PDF page numbers; follow-up questions work |
| Quiz | 3-15 multiple-choice questions, easy/medium/hard, instant feedback and score |
| Flashcards | Flip cards from your notes; arrow keys and space bar supported |
| Compare | Shared ideas, differences and unique points of two texts |
| History | Every result saved per browser; export as Markdown; 7-day activity chart |

Document library: upload PDF, DOCX or TXT once, then reuse it in every tool with **Use selected document**. Files are private to your browser. Light and dark themes, keyboard accessible, works on phones.

## Setup (Windows / VS Code)

1. Open the project folder in VS Code and open a terminal.
2. Create and activate a virtual environment:
   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks this, use a Command Prompt terminal and run `.venv\Scripts\activate.bat`.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy `.env.example` to `.env` and put your own key in `GROQ_API_KEY` (Get a key from https://console.groq.com/keys). Never share or upload `.env`.
5. Start the app:
   ```bash
   python app.py
   ```
6. Open http://127.0.0.1:5000

On macOS/Linux use `python3 -m venv .venv` and `source .venv/bin/activate`.

## Run the tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```
The tests use fake AI responses, so they need no API key and use no quota.

## Project layout

```
app.py              Flask API, database, Groq calls
templates/index.html
static/             style.css, app.js, theme.js, vendor/ (marked + DOMPurify, bundled so it works offline)
tests/              pytest suite (24 tests)
data/               SQLite database and secret key (created automatically, git-ignored)
.env.example        copy to .env
```

## Settings (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | none | Required |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Text model |
| `NEXORA_EMBED_DIM` | `256` | Size of local document-search vectors |
| `FLASK_SECRET_KEY` | auto | Leave blank to auto-generate (saved in `data/.secret_key`) |
| `RATE_LIMIT_PER_MINUTE` | `30` | AI calls per browser per minute |
| `MAX_INDEX_CHARS` | `150000` | Longest document that is fully indexed |
| `FLASK_DEBUG` | `1` | Set `0` for anything except local development |

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Key and model status |
| POST | `/api/summarize` | Summary |
| POST | `/api/examfocus` | Study pack |
| POST | `/api/quiz` | MCQs (`count`, `difficulty`) |
| POST | `/api/flashcards` | Flashcards (`count`) |
| POST | `/api/compare` | Compare two texts |
| POST | `/api/upload` | Extract, chunk, embed and store a document |
| GET | `/api/documents` | Your documents |
| GET | `/api/documents/<id>/text` | Stored text of a document |
| DELETE | `/api/documents/<id>` | Delete a document and its passages |
| POST | `/api/chat` | Question answering with sources |
| GET / DELETE | `/api/history` | List / clear history |
| GET | `/api/history/export` | Download history as Markdown |
| DELETE | `/api/history/<id>` | Delete one entry |
| GET | `/api/analytics` | Counts and 7-day activity |

All POST/DELETE calls need the header `X-Requested-With: nexora` (the web app sends it; this blocks cross-site request forgery).

## Limits and honest caveats

- Needs internet and a Groq API key. Free-tier keys have quotas; the app shows a clear message when one is hit.
- Scanned (image-only) PDFs have no text layer and are rejected; OCR is not included.
- Each AI tool accepts up to 40,000 characters at a time.
- AI answers can be wrong. Check the cited passages before relying on an answer. Practice questions are not predictions of real exam questions.
- Privacy is per browser (a cookie identifies you), not per account. There are no logins, so do not host this on the public internet as-is. For a shared deployment add real authentication, HTTPS and a production server (for example `waitress` on Windows or `gunicorn` on Linux), and set `FLASK_DEBUG=0`.

## Ideas for next steps

User accounts, OCR for scanned PDFs, streaming responses, study-plan generator, spaced-repetition scheduling for flashcards, and Docker packaging.


## Groq migration notes

Text generation uses Groq's OpenAI-compatible API. Document retrieval uses a local
scikit-learn `HashingVectorizer`, so uploading/searching documents does not require
a separate embedding API. This is a lightweight keyword-feature method, not a
semantic embedding model. After switching from an older Gemini database, upload
your documents again so their stored vectors use the new local format.
