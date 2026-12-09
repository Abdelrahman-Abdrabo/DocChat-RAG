# DocChat

Ask questions about your own documents and get answers backed by them.
Upload PDF, DOCX, TXT or MD files into a small web app, ask in English or Arabic,
and every answer is checked against your documents before it is shown.

The pieces are LangChain components and the pipeline is a small LangGraph graph,
short enough to read in one sitting. Everything runs on free tools: a free LLM API
key and local embeddings. No paid services.

## Features

- Upload one or more documents (PDF, DOCX, TXT, MD) and chat with them
- Hybrid search: finds passages by keywords (BM25) and by meaning (local embeddings), then merges the two rankings
- Built-in verification: a second LLM call checks each answer against the found passages
- Automatic retry: a rejected answer is rewritten with feedback, at most 2 times
- Works with English and Arabic documents (multilingual embedding model)
- Debug mode prints the retrieved passages in the terminal so you can see what the model saw
- One config file (`.env`) switches the LLM provider: Groq, Gemini, OpenRouter, or offline with Ollama

## How it works

![Project map](docs/infographic.png)

1. **Load** - LangChain document loaders read each file as text (`docchat/loaders.py`).
2. **Split** - LangChain's `RecursiveCharacterTextSplitter` cuts the text into overlapping chunks, breaking at paragraph or sentence ends (`docchat/loaders.py`).
3. **Search** - for each question, two LangChain retrievers rank the same chunks: `BM25Retriever` by keywords, and a vector store by meaning. `EnsembleRetriever` merges both rankings with rank fusion and the best chunks win (`docchat/retriever.py`).
4. **Answer, then check** - a LangGraph graph writes an answer from those chunks, a second call checks it against the same chunks, and a rejected answer is rewritten with the checker's feedback (`docchat/pipeline.py`).

### The graph (`docchat/pipeline.py`)

```
START
  |
retrieve ----- nothing found -----> END
  |
generate
  |
verify ---- supported ------------> END
  |
  +-------- rejected ---> back to generate (at most 2 extra tries)
```

Three nodes and two conditional edges, nothing else:

- **The state** is a `TypedDict` called `ChatState`: the question, the chunks found, the current answer, the checker's feedback, the verdict, and how many attempts we have made.
- **`retrieve`** asks the hybrid retriever for the best chunks. It prints them when debug mode is on.
- **`generate`** fills the answer prompt and calls the answer model. On a retry the prompt also carries the checker's complaints.
- **`verify`** fills the checker prompt, calls the checker model, and parses its JSON reply.
- **`after_retrieve`** stops the graph when no chunks were found, so the model is never called with an empty context.
- **`after_verify`** stops when the answer is supported, and goes back to `generate` when it is not, until `max_retries` is used up.

Every node is a plain function: it receives the state and returns only the keys it changed.
Read `build_graph` from top to bottom and you have seen the whole flow.

### Which LangChain piece does what

| Job | LangChain class | File |
|---|---|---|
| Read PDF / DOCX / TXT / MD | `PyPDFLoader`, `Docx2txtLoader`, `TextLoader` | `loaders.py` |
| Cut into overlapping chunks | `RecursiveCharacterTextSplitter` | `loaders.py` |
| Text to vectors | `HuggingFaceEmbeddings` | `embeddings.py` |
| Keyword search | `BM25Retriever` | `retriever.py` |
| Meaning search | `InMemoryVectorStore` + `.as_retriever()` | `retriever.py` |
| Merge the two rankings | `EnsembleRetriever` (rank fusion) | `retriever.py` |
| The two prompts | `ChatPromptTemplate` | `pipeline.py` |
| The chat models | `ChatOpenAI` (any OpenAI-compatible server) | `llm.py` |
| Answer as plain text | `StrOutputParser` | `pipeline.py` |
| Checker reply as JSON | `JsonOutputParser` | `pipeline.py` |
| The pipeline itself | `StateGraph` (LangGraph) | `pipeline.py` |

Two things worth knowing about LangChain 1.x, in case you go looking for these classes:

- `EnsembleRetriever` now lives in the `langchain-classic` package, not in `langchain` itself.
- `BM25Retriever` and the file loaders live in `langchain-community`. That package prints a sunset notice when it is imported; it still works, and it is where the loaders and BM25 are today.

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
  `LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/` and
  `LLM_MODEL=gemini-2.0-flash`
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
| `vector_weight` | 0.5 | Meaning vs keyword balance in the hybrid retriever (0 = keywords only, 1 = meaning only) |
| `max_retries` | 2 | Rewrites after a failed verification |

Debug mode prints the retrieved chunks in the terminal. It is on by default;
set `DOCCHAT_DEBUG=0` in `.env` to turn it off.

## Troubleshooting

**The app says `LLM_API_KEY is missing`**
You did not create `.env`, or the key line is empty. Copy `.env.example` to `.env` and paste your key.

**`ModuleNotFoundError: No module named 'langchain_...'`**
The LangChain packages are not installed in the environment you are running from.
Activate the virtual environment and run `pip install -r requirements.txt` again.

**Error 429 / rate limit from Groq**
The free tier limits requests per minute and per day. Wait a minute and ask again.
Verification and retries use extra calls, so heavy use hits the limit faster.

**The answer says the information is not available, but you know it is in the document**
Look at the terminal: debug mode prints the chunks that were found.
- If the right text is there, the model missed it - try a bigger model in `.env` (for example `llama-3.3-70b-versatile` on Groq).
- If the right text is missing, retrieval missed it - raise `top_k`, or lower `chunk_size` so chunks focus on smaller topics, or raise `vector_weight` toward 0.7 if the question uses different wording than the document.

**A `.txt` file fails to load**
Text files are read as UTF-8. If a file was saved in an older Windows encoding, open it in Notepad and save it again as UTF-8.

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
│   ├── loaders.py     # LangChain loaders + text splitter
│   ├── embeddings.py  # Local text vectors (HuggingFaceEmbeddings), free, multilingual
│   ├── retriever.py   # Hybrid search: BM25 + vectors, fused by EnsembleRetriever
│   ├── llm.py         # The two chat models, for any OpenAI-compatible provider
│   └── pipeline.py    # The LangGraph graph: retrieve -> generate -> verify -> retry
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