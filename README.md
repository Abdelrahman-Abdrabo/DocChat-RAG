# DocChat

Ask questions about your own documents and get answers backed by them.
Upload PDF, DOCX, TXT or MD files into a small web app, ask in English or Arabic,
and every answer is checked against your documents before it is shown.

Everything runs on free tools: a free LLM API key and local embeddings. No paid services.

## Features

- Upload one or more documents (PDF, DOCX, TXT, MD) and chat with them
- Hybrid search: finds passages by meaning (local embeddings) and by keywords (BM25)
- Built-in verification: a second LLM call checks each answer against the found passages
- Automatic retry: a rejected answer is rewritten with feedback, at most 2 times
- Works with English and Arabic documents (multilingual embedding model)
- Debug mode prints the retrieved passages in the terminal so you can see what the model saw
- One config file (`.env`) switches the LLM provider: Groq, Gemini, OpenRouter, or offline with Ollama

## How it works

![Project map](docs/infographic.png)

1. **Load** - each file is read as text and cut into overlapping chunks, breaking at paragraph or sentence ends (`docchat/loaders.py`).
2. **Search** - for each question, the chunks are ranked two ways: by meaning (local embeddings) and by keywords (BM25). The two rankings are merged with reciprocal rank fusion and the top chunks win (`docchat/retriever.py`).
3. **Answer** - the LLM writes an answer using those chunks, in the same language as the question (`docchat/pipeline.py`).
4. **Verify** - the LLM checks the answer against the chunks and reports which claims are supported. Rejected answers are rewritten with the feedback, up to 2 retries (`docchat/pipeline.py`).

## Getting started (beginners)

### What you need

- Windows 10 or 11 (Linux and macOS work too)
- Python 3.11 or newer - download from https://www.python.org/downloads/
  During install, tick the box **"Add python.exe to PATH"**.
- A free Groq API key:
  1. Go to https://console.groq.com and create a free account.
  2. Open "API Keys" and create a key. Copy it somewhere safe.

### Install and run

Open a terminal (PowerShell or Command Prompt) in the project folder and run:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create your `.env` file from the example:

```powershell
copy .env.example .env
```

Open `.env` in Notepad and paste your Groq key after `LLM_API_KEY=`:

```
LLM_API_KEY=gsk_your_key_here
```

Start the app:

```powershell
python -m docchat.app
```

The terminal prints a local link like `http://127.0.0.1:7860`. Open it in your browser,
upload a document, and ask a question about it.

First run downloads the embedding model (about 100 MB), so it takes a minute. After that it is cached.

### Use a different free LLM

Edit `.env`, no code changes:

- **Groq** (default): key from https://console.groq.com
- **Gemini free tier**: key from https://aistudio.google.com, then set
  `LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/` and `LLM_MODEL=gemini-2.0-flash`
- **Ollama** (offline, runs fully on your machine): install https://ollama.com, run
  `ollama pull llama3.2`, then set `LLM_PROVIDER=ollama` and `LLM_MODEL=llama3.2`

Embeddings always run locally, so no key is needed for them.

### Settings you can tune

In `docchat/config.py`:

| Setting | Default | What it does |
|---|---|---|
| `chunk_size` | 1000 | Characters per chunk |
| `chunk_overlap` | 100 | Characters shared between neighboring chunks |
| `top_k` | 5 | Chunks sent to the LLM per question |
| `vector_weight` | 0.5 | Meaning vs keyword balance (0 = keywords only, 1 = meaning only) |
| `max_retries` | 2 | Rewrites after a failed verification |

Debug mode prints the retrieved chunks in the terminal. It is on by default;
set `DOCCHAT_DEBUG=0` in `.env` to turn it off.

## Troubleshooting

**The app says `LLM_API_KEY is missing`**
You did not create `.env`, or the key line is empty. Copy `.env.example` to `.env` and paste your key.

**Error 429 / rate limit from Groq**
The free tier limits requests per minute and per day. Wait a minute and ask again.
Verification and retries use extra calls, so heavy use hits the limit faster.

**The answer says the information is not available, but you know it is in the document**
Look at the terminal: debug mode prints the chunks that were found.
- If the right text is there, the model missed it - try a bigger model in `.env` (for example `llama-3.3-70b-versatile` on Groq).
- If the right text is missing, retrieval missed it - raise `top_k`, or lower `chunk_size` so chunks focus on smaller topics, or raise `vector_weight` toward 0.7 if the question uses different wording than the document.

**Answers feel cut off or empty**
Some models (like `gpt-oss`) think before answering and use up tokens. `llm.py` already allows 2000 tokens per reply; if you lowered it, raise it back.

**`pip` or `python` is not recognized**
Python was installed without "Add to PATH". Reinstall and tick that box, or use the `py` command instead of `python`.

## Project structure

```
docchat-rag/
├── docchat/
│   ├── app.py         # Gradio web app: upload, chat, verification tab
│   ├── config.py      # All settings, read from .env
│   ├── loaders.py     # Read PDF/DOCX/TXT/MD and cut text into chunks
│   ├── embeddings.py  # Local text vectors, free, multilingual
│   ├── retriever.py   # Hybrid search: BM25 keywords + meaning, rank fusion
│   ├── llm.py         # One client for any OpenAI-compatible provider
│   └── pipeline.py    # The flow: retrieve -> answer -> verify -> retry
├── tests/
│   └── test_core.py   # Offline tests with fake models
├── .env.example       # Template for your keys and provider choice
├── requirements.txt
└── README.md
```

## Development

```powershell
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

The tests use fake models, so they run offline in a few seconds.
A GitHub Actions workflow runs them automatically on every push.

## License

MIT - see `LICENSE`.
