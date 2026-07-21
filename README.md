# Research Buddy

Research Buddy is a locally-hosted, AI-powered research assistant. It leverages an agentic workflow to decompose user queries, retrieve relevant information across multiple sources (Web, ArXiv, and local PDF documents), and synthesize a comprehensive markdown-formatted report with proper citations.

## Features

- **Multi-Source Retrieval**: Simultaneously searches the web (DuckDuckGo), academic literature (ArXiv), and a local vector database of PDFs.
- **Local Language Model**: Uses `Qwen/Qwen2.5-1.5B-Instruct` natively via Hugging Face Transformers. Completely local execution without relying on third-party commercial APIs.
- **Agentic Workflow**: Powered by LangGraph to intelligently refine queries, fetch context from multiple tools in parallel, deduplicate findings, and generate a final coherent response.
- **Local PDF Processing**: Automatically extracts text from PDFs using PyMuPDF and stores vector embeddings in a persistent ChromaDB instance.
- **LLMOps and Observability**: Deep integration with Arize Phoenix for local trace capturing and offline LLM-as-a-judge evaluation (measuring Faithfulness and Correctness).
- **Interactive Web Interface**: A responsive, vanilla HTML/JS/CSS frontend with dark mode that renders markdown reports dynamically.

## Prerequisites

- Python 3.10+
- (Optional but recommended) A CUDA-compatible GPU to run the Hugging Face model locally with acceptable inference speeds.

## Setup Instructions

### 1. Create a Virtual Environment

Create and activate a Python virtual environment to isolate dependencies:

```bash
python -m venv researchBuddyEnv
# On Linux/macOS or WSL:
source researchBuddyEnv/bin/activate
# On Windows PowerShell:
.\researchBuddyEnv\Scripts\Activate.ps1
```

### 2. Install Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

### 3. Ingest Local PDFs

To query local documents, place your PDF files into the `local_papers/` directory at the root of the project. Then, build the local ChromaDB vector index by running:

```bash
export PYTHONPATH=backend
python backend/tools/pdf_loader.py
```

*Note: This script currently parses all PDFs in the folder and appends them to the database. If you add new PDFs, you should run this script again, but be aware that it may duplicate existing vectors unless you clear the `chroma_db/` directory first.*

### 4. Run the Application

Start the FastAPI backend server (which automatically serves the frontend):

```bash
export PYTHONPATH=backend
python backend/main.py
```

*Note: The first time you run this, it will download the Hugging Face model weights for Qwen 2.5, which may take some time depending on your internet connection.*

### 5. Access the Interface

Open your web browser and navigate to:
`http://localhost:8000/`

You can now type in research queries and interact with the assistant.

## LLMOps: Observability & Evaluation

Research Buddy is instrumented with Arize Phoenix.

**Viewing Traces:**
When you run the main server, Phoenix will automatically boot up locally. You can view application traces, LLM calls, and retrieval contexts by visiting:
`http://localhost:6006/`

**Offline Evaluation:**
To test the quality of the LLM responses against a set of mock queries, you can run the offline evaluation script. It uses Phoenix's `CorrectnessEvaluator` and `FaithfulnessEvaluator` alongside the local Qwen model as a judge:

```bash
export PYTHONPATH=backend
python backend/evaluate.py
```
