# Antigravity Chat: Production-Grade Multi-Session RAG Assistant

A production-ready Enterprise Retrieval-Augmented Generation (RAG) assistant designed for processing, indexing, and chatting with multiple PDF documents. Built with Python, Streamlit, OpenRouter, LangChain, FAISS, and SQLite.

## 🚀 Key Features

* **Multi-Session Chat**: Create, search, rename, and delete independent chat sessions with isolated memories, similar to ChatGPT or Claude.
* **Stepped PDF Processing**: Upload multiple PDF documents, split them semantically, assign unique chunk IDs, and index them into a FAISS vector database.
* **Persistent Chat Memory**: Combines SQLite message history with incremental, LLM-powered summarization and profile facts extraction to preserve long-term context.
* **Analytics & Performance Dashboard**: Audit API token consumption, count request history, analyze processing latencies, and track estimated OpenRouter API costs.
* **Centralized Structured Logging**: All system activities, retrieval timings, LLM latencies, and exceptions are routed to `logs/app.log`.
* **Automatic Startup Health Checks**: Validates configuration parameters, file permissions, database access, and embedding model initialization at startup.
* **Advanced RAG Pipeline**: Implements query context resolution, intent routing, MMR-like diversity filtering, sentence compression, and chronological page ordering.
* **Security Barriers**: File upload size limits (15MB), path traversal guards, and secure sanitization to protect host filesystems.

---

## 🛠️ Technology Stack

* **Frontend UI**: [Streamlit](https://streamlit.io/) (with custom CSS stylesheet)
* **LLM Integration**: [OpenRouter API](https://openrouter.ai/) (configured via standard OpenAI SDK client)
* **Vector Store**: [FAISS](https://github.com/facebookresearch/faiss)
* **Embeddings**: [HuggingFace Embeddings](https://huggingface.co/sentence-transformers) (Local model: `all-MiniLM-L6-v2`)
* **Metadata & History Database**: [SQLite](https://www.sqlite.org/) (configured in concurrency-friendly WAL mode)
* **Document Parser**: [LangChain PyPDF Loader](https://python.langchain.com/) & [RecursiveCharacterTextSplitter](https://python.langchain.com/)

---

## 📐 System Architecture

The following Mermaid diagram outlines the data flow and system architecture:

```mermaid
graph TD
    User([User Client]) -->|Interact / Query / Upload| UI[Streamlit UI - app.py]
    UI -->|Run Health Validation| Health[Health Checks - health.py]
    UI -->|Display Usage Charts| Dashboard[Dashboard - dashboard.py]
    
    %% PDF Processing Flow
    UI -->|Upload PDF| Parser[PDF Parser - pdf_processor.py]
    Parser -->|Retrieve Embeddings Model| HF[Embeddings Cache - sentence-transformers]
    Parser -->|Store / Merge Chunks| FAISS[(FAISS Vector Index)]
    
    %% Chat Execution Flow
    UI -->|User Question| Memory[Chat Memory - memory.py]
    Memory -->|Load / Save History| DB[(SQLite DB - WAL Mode)]
    Memory -->|Rewrite Query context| LLMClient[OpenRouter LLM - llm.py]
    
    UI -->|Trigger Retrieval| RAG[RAG Engine - rag.py]
    RAG -->|Similarity & MMR Search| FAISS
    RAG -->|Inject Relevant Context| LLMClient
    
    LLMClient -->|Estimate Costs & Log Metrics| DB
    LLMClient -->|Write Logs| Logger[(logs/app.log)]
    LLMClient -->|Generate Output| UI
```

---

## 📂 Project Structure

```text
Ai-Chatbot/
│
├── chatbot/
│   ├── __init__.py
│   ├── health.py          # Startup health validation checks
│   ├── llm.py             # OpenRouter client configuration & response logic
│   ├── logger.py          # Centralized file and stream logging setup
│   ├── memory.py          # Chat session summary and profile memory
│   ├── pdf_processor.py   # Secure PDF loading, splitting and indexing
│   ├── rag.py             # Advanced intent classification & retrieval
│   └── tools.py           # Registered assistant tools (Calculator, Web Search)
│
├── data/                  # Local folder for temporary uploads & memory cache files
│
├── logs/                  # Standard folder for structured system app.log
│
├── vector_store/          # Local FAISS index files
│
├── app.py                 # Streamlit application entry point
├── config.py              # Configuration manager & type casting for environment
├── dashboard.py           # Analytics metrics, graphs and usage stats
├── database.py            # SQLite thread-safe connection pool manager
├── style.css              # Custom premium stylesheet (Glassmorphism design)
│
├── Dockerfile             # Multi-stage Docker deployment definition
├── .dockerignore          # Docker build exclusion rules
├── .gitignore             # Git ignored files list
├── LICENSE                # Open source MIT License details
├── requirements.txt       # Project dependencies manifest
└── README.md              # Project documentation
```

---

## ⚙️ Configuration & Environment Variables

Create a `.env` file in the root directory to store your API credentials and folder configurations:

```env
# OpenRouter API Credentials
OPENROUTER_API_KEY=your-openrouter-api-key-here

# Target LLM Model (e.g. openrouter/free, google/gemini-2.5-flash)
MODEL_NAME=openrouter/free

# Database Configuration
DATABASE_NAME=chatbot.db

# RAG Splitter Configurations
CHUNK_SIZE=800
CHUNK_OVERLAP=150
TOP_K=6

# Conversation Controls
MAX_CHAT_HISTORY=10
RECENT_DIALOGUE_COUNT=6
SIMILARITY_THRESHOLD=1.35
```

---

## 📥 Installation Guide

### Prerequisites
* Python 3.10 or 3.11 installed
* SQLite3 installed

### 1. Clone the repository
```bash
git clone https://github.com/ParthBhalani016/Git_1lec.git
cd Git_1lec
```

### 2. Set up virtual environment
On Windows:
```powershell
python -m venv .venv
.venv\Scripts\activate
```
On Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 Running the Application

### Running Locally
To launch the chatbot assistant, run the Streamlit app:
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

### Running with Docker
#### Build the Docker Image
```bash
docker build -t antigravity-chat:latest .
```
#### Start the Container
```bash
docker run -d -p 8501:8501 --env-file .env --name antigravity-chat-instance antigravity-chat:latest
```
Access the application at `http://localhost:8501`.

---

## 🧪 Testing

We have built a suite of basic unit tests for validating key components (RAG, memory, database, health parameters).

Run tests using:
```bash
.venv/Scripts/python -m unittest discover -s tests
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](file:///c:/Users/LENOVO/Downloads/Ai-Chatbot/LICENSE) file for details.
