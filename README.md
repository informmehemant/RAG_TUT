# DAY 2: Deep Dive into RAG & Metadata Ingestion

Building on Day 1, we’ve moved from simple text arrays to parsing complex PDFs with metadata persistence. This guide focuses on the "Inference & Ingestion" phase, specifically the `ingest_documents` method.

---

## The `ingest_documents` Method: How it Works

The `ingest_documents` method is the core "Brain-Building" engine of your RAG system. It transforms raw PDF pages into a searchable **Vector Database**. 

### Code Explanation:
```python
def ingest_documents(self, documents: Union[List[str], List[Document]]):
    """Splits and indexes documents with metadata-preservation (page numbers)."""
    if not documents:
        return

    # 1. Smart Chunking
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    
    # 2. Metadata Preservation Logic
    if isinstance(documents[0], str):
        splits = text_splitter.create_documents(documents)
    else:
        # Crucial for PDF: preserve metadata like 'page_number'
        splits = text_splitter.split_documents(documents)
    
    # 3. Vectorization & Storage
    self.vectorstore = Chroma.from_documents(
        documents=splits, 
        embedding=self.embeddings,
        collection_name="security_knowledge_base"
    )
```

### Key Logic Steps:
1.  **Input Flexibility**: The method handles both raw strings and LangChain `Document` objects.
2.  **Recursive Splitting**: We use a 1000-character window with a 100-character overlap. This ensures sentences cut at the chunk boundary don't lose their semantic context.
3.  **The `split_documents` Advantage**: Unlike `create_documents`, the `split_documents` function automatically propagates metadata (like source filename and page number) from the original PDF page to **every small chunk** created from it.
4.  **Semantic Indexing**: `Chroma` uses the `gemini-embedding-001` model to convert these chunks into high-dimensional vectors (math representations of meaning).

---

## ⚠️ Pitfalls & Troubleshooting (Day 1 & Day 2)

Here are the critical "gotchas" encountered during the development of this engine:

### 1. `uv` Virtual Environment "Laxity"
*   **Pitfall**: Running `uv init` doesn't immediately create a `.venv`. 
*   **Resolution**: Run `uv sync` or `uv add` to force the environment creation before running your script.

### 2. The `.env` Location Bug
*   **Pitfall**: Placing the `.env` file inside the `.venv/` folder results in `ValueError: Missing API Key`.
*   **Resolution**: Always keep `.env` in the **Project Root** where your `main.py` is executed.

### 3. Namespace Conflicts (`langchain` vs `langchain_core`)
*   **Pitfall**: `ModuleNotFoundError: No module named 'langchain'`.
*   **Resolution**: Modern LangChain uses `langchain_core` for foundational classes. Avoid the heavy `langchain` package when `langchain_core` or `langchain_community` is sufficient.

### 4. 2026 Model Deprecation (The 404 Error)
*   **Pitfall**: `404 NOT_FOUND` when using `text-embedding-004`.
*   **Resolution**: This model was retired in Jan 2026. Use **`gemini-embedding-001`** as the modern stable replacement.

### 5. SDK Naming Convention
*   **Pitfall**: `404 NOT_FOUND` when using the `models/` prefix (e.g., `models/gemini-1.5-flash`).
*   **Resolution**: The new `google-genai` SDK expects the model ID directly (e.g., `"gemini-1.5-flash"`).

### 6. Binary Parsing Requirements
*   **Pitfall**: `ImportError: pypdf not found` despite having LangChain installed.
*   **Resolution**: You must manually run **`uv add pypdf`**. The PDF loader package (`PyPDFLoader`) requires this specific library to parse PDF binaries.
