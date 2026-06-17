# Alma-Mater-AI

A local chatbot that searches Arellano University PDF documents and answers questions using Ollama + LangChain.

## What this project does

- Loads PDF documents from `au_docs/`
- Splits them into searchable chunks
- Stores embeddings in a local Chroma database
- Uses Ollama with `llama3` to answer questions based on retrieved document context

## Prerequisites

- Python 3.10 or newer
- Ollama installed and running locally
- Windows PowerShell or another terminal

## Setup

1. Open a terminal in the project folder.
2. If you do not already have a virtual environment, create one:

```powershell
python -m venv .venv
```

3. Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

4. Upgrade pip and install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install langchain langchain-community langchain-chroma langchain-ollama langchain-text-splitters pypdf
```

## Ollama setup

1. Install Ollama from https://ollama.ai/ if needed.
2. Start Ollama in a separate terminal:

```powershell
ollama serve
```

3. Download the required Ollama models:

```powershell
ollama pull llama3
ollama pull nomic-embed-text
```

## Running the app

With the virtual environment active and Ollama running, run:

```powershell
python app.py
```

The chatbot will start and prompt you for questions.

Type `exit` to quit.

## How it works

1. The app checks for a local Chroma database in `chroma_db/`.
2. If the database does not exist, it loads the PDFs from `au_docs/`, splits them into chunks, and builds the vector database.
3. It then uses Ollama embeddings and the `llama3` model to answer questions from the retrieved document context.

## Troubleshooting

- If you see `ModuleNotFoundError: No module named 'langchain_community'`, make sure your virtual environment is activated and the dependencies are installed.
- If Ollama cannot connect, verify that `ollama serve` is running and listening on the default local port.
- If the app hangs on the first run, it may be building the database; wait until the process finishes.

## Folder structure

- `app.py` — main application script
- `au_docs/` — PDF documents used by the chatbot
- `chroma_db/` — local Chroma database directory (created automatically)
- `.venv/` — local Python virtual environment (should not be committed)
- `.gitignore` — files and folders excluded from git
