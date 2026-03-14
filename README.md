# Document Q&A Agent (LangGraph & Streamlit)

A Retrieval-Augmented Generation (RAG) Streamlit application that allows users to upload documents (PDF/TXT) and ask questions. It uses LangChain, FAISS, and LangGraph to manage the reasoning workflows with a Groq LLM (Llama 3 8B).

## Features

*   **Document Upload**: Support for PDF and TXT files.
*   **Vector Search**: Document chunking and embedding using `sentence-transformers` and FAISS CPU vector storage.
*   **Agentic Workflows**: Uses **LangGraph** to route queries and utilize advanced tools (Wikipedia & Document Retrieval bindings) conditionally via a React Agent architecture.
*   **Fast & Open Source Model**: Uses `llama3-8b-8192` powered by Groq.
*   **Streamlit UI**: A clean chat interface for continuous prompting and Q&A.

## Architecture

The workflow is built upon:
1.  **Document Processor** (`src/document_ingestion/document_processing.py`): Parses and splits inputs into ingestible chunks.
2.  **Vector Store** (`src/vectorstore/vectorstore.py`): Initializes HuggingFace embeddings (`all-MiniLM-L6-v2`) and manages the FAISS retriever.
3.  **Nodes** (`src/nodes/`): 
    *   Classic Document Retrieval Node (`nodes.py`).
    *   ReAct Agent Node (`reactnode.py`) containing tool bindings to augment the context and response dynamically.
4.  **Graph Builder** (`src/graph_builder/graph_builder.py`): Compiles the system logic via `StateGraph`.

## Setup & Installation

**Prerequisites:** Python 3.9+ 

1. **Clone the repository:**
```bash
git clone https://github.com/paras-chinchalkar/document-based-chatbot.git
cd document-based-chatbot
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

*(Note: dependencies include `streamlit`, `langchain`, `langchain-community`, `langchain-groq`, `langgraph`, `faiss-cpu`, `sentence-transformers`, `pypdf`, `wikipedia`)*

## Running the App

Run the application locally from the root of the project:

```bash
streamlit run src/streamlit_app.py
```

1. Enter your **Groq API Key** in the sidebar.
2. Upload one or more PDF/TXT files.
3. Click **Process Documents**.
4. Start chatting with the agent!

## Environment Variables
The application allows you to type your API key dynamically into the UI (in the sidebar), so setting up an `.env` file for the API key is optional. However, if using standalone modules outside Streamlit, you may define `GROQ_API_KEY` directly in your environment.
