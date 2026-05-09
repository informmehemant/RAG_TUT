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

---

## DAY 3: Invoice PDF RAG Construct & Structured Information Extraction

On Day 3, we transitioned from general conversational RAG (Security Document Q&A) to **Strict, Structured Information Extraction** from multi-page Invoice PDFs. 

### Modular Architecture Created:
```
invoice_rag/
├── __init__.py
├── models.py        # Strict Pydantic extraction schemas
├── extractor.py     # PDF parsing & optimized invoice text splitting
└── vectorstore.py   # Persistent ChromaDB setup & metadata-isolated retrieval
```

### Key Engineering Findings & Learnings:

#### 1. Structured Output Modeling (`models.py`)
*   **The Concept**: Generative models are naturally loose with formatting. To use LLMs in standard business workflows, we must force them to return strict, typed schemas.
*   **Implementation**: We designed nested `BaseModel` structures using Pydantic:
    ```python
    class LineItem(BaseModel):
        description: Optional[str] = Field(None, description="what the Item/service is")
        quantity: float = Field(description="How many units")
        unit_price: float = Field(description="price per unit")
        total: float = Field(description="Total Price = quantity * unit_price")
    ```
*   **Key Insight**: Providing detailed `Field(description="...")` properties is crucial. LangChain automatically extracts these descriptions and maps them directly into the LLM system instructions, maximizing extraction accuracy.
*   **Default Values Rule**: For strictly required fields (like `total_amount`), we must never assign a `None` default to avoid Pydantic v2 runtime validation failures.

#### 2. Tuning Chunk Size for Invoices (`extractor.py`)
*   **The Concept**: Traditional document chunks are large (e.g., 1000–2000 characters). For invoices, this is too coarse because multiple independent numbers (e.g., vendor registration details and line items) blend together.
*   **Implementation**: We configured our "Smart Scissors" splitter to:
    *   `chunk_size = 600`
    *   `chunk_overlap = 50`
*   **Key Insight**: Small chunks keep dense tables and individual items tightly focused. A 50-character overlap acts as a safety margin, preventing critical labels (e.g., "Balance Due:") from getting severed from their values (e.g., "$1,500.00") across chunk boundaries.

#### 3. Strict Context Isolation via Metadata Filtering (`vectorstore.py`)
*   **The Concept (Database Cross-Pollination)**: If multiple invoices are ingested into the database, asking the vector store for "total amount due" would fetch matching documents from various unrelated files.
*   **Implementation**: 
    1. During ingestion, we overrode the document's `"source"` metadata to store just the local file's basename (e.g., `invoice_123.pdf`) rather than the full absolute system path.
    2. We built a retriever that supports a dynamic file filter:
    ```python
    if source_file:
        search_kwargs["filter"] = {"source": source_file}
    ```
*   **Key Insight**: This isolates search queries to a single document space, guaranteeing that the LLM extracts numbers *only* from the specific file we are processing. It completely eliminates cross-document mixing!

