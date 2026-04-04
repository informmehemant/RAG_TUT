# LangChain Basics: RAG Implementation & Dev Notes and the pitfalls encountered

This project explores building a simple Retrieval-Augmented Generation (RAG) system using LangChain, Google Generative AI (Gemini), and ChromaDB. Below is a breakdown of the code and the critical developer notes and "gotchas" discovered while setting up the project.

---

## Technical Learnings & Troubleshooting Gotchas

### 1. `uv` Package Manager Behavior

When initializing a new project using `uv init`, it acts as a quick scaffold tool. It generates files like `pyproject.toml` and `.python-version` but **does not** automatically create the `.venv` virtual environment or the `uv.lock` file immediately. `uv` relies on "lazy, just-in-time" generation.

- To trigger the environment and lockfile creation, you simply run `uv sync`, use `uv add <package>`, or implicitly trigger it by executing your code: `uv run python main.py`.

### 2. Environment Variable Placement (`.env`)

When using `python-dotenv` (`load_dotenv()`), it automatically looks for a `.env` file in the directory where your script is being run.

- **Gotcha:** If you mistakenly place the `.env` inside the `.venv/` folder, `dotenv` won't find it, resulting in a `ValueError: Missing API Key` error. The `.env` file must live in the root directory alongside `main.py`.

### 3. Modernizing LangChain Imports (`langchain` vs `langchain_core`)

In modernized LangChain versions, avoid importing core components directly from the heavy `langchain` meta-package when possible.

- Instead of `from langchain.schema.runnable import ...`, use `from langchain_core.runnables import ...`.
- This prevents `ModuleNotFoundError: No module named 'langchain'` because `langchain_core` is automatically installed as a lightweight dependency with packages like `langchain-community`, without needing the bloated, legacy `langchain` package itself.

### 4. 2026 Google Generative AI Embeddings Deprecation (`404 NOT_FOUND`)

This is arguably the most critical "hidden" issue. If you use older model strings like `models/embedding-001` or `text-embedding-004`, the Google GenAI SDK will crash with a `404 NOT_FOUND` error.

- **Why:** The `text-embedding-004` model was officially shut down and reached its end-of-life in **January 2026**.
- **Solution:** Always use the recommended stable version: `model="gemini-embedding-001"`.

## Summary of Pitfalls & Their Resolutions

| Pitfall | Symptoms | Resolution |
| :--- | :--- | :--- |
| **Silent `uv` Scaffolding** | No `.venv` or `uv.lock` after `uv init` | These are "lazy-loaded". Run `uv sync` or `uv add` to force their creation. |
| **Legacy Imports** | `ModuleNotFoundError: No module named 'langchain'` | Swap `langchain.schema` imports for `langchain_core`. `langchain_core` is a lightweight dependency that ships with community plugins. |
| **Misplaced `.env`** | `ValueError: Missing API Key` | Move `.env` from `.venv/` or other subfolders to the **Project Root**. `load_dotenv()` defaults to the current working directory. |
| **Model Deprecation** | `404 NOT_FOUND` for `text-embedding-004` | Use `gemini-embedding-001`. The 004 model was retired in Jan 2026. |
| **SDK Prefix Error** | `404 NOT_FOUND` when using `models/` prefix | The new `google-genai` SDK used by LangChain expects the model name naked (e.g., `"gemini-embedding-001"` instead of `"models/gemini-embedding-001"`). |

---

## Code Execution Breakdown (`main.py`)

Here is a line-by-line explanation of the core RAG logic located in `main.py`:

### 1. Imports

```python
import os
import logging
from typing import List, Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
```

- Standard libraries (`os`, `logging`, `typing`) handle basic system logic.
- `dotenv` loads the hidden `GOOGLE_API_KEY` from our root `.env` file.
- LangChain components define the LLM API endpoints (`ChatGoogleGenerativeAI`), our vector database (`Chroma`), our chunking system logic (`RecursiveCharacterTextSplitter`), and LCEL expression building blocks (`RunnablePassthrough`, `StrOutputParser`, `ChatPromptTemplate`).

### 2. Configuration & State

```python
load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SecurityRAGEngine:
    def __init__(self, model_name: str = "gemini-3.1-flash-lite-preview"):
        self.api_key = os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Missing API Key")

        # Initialize the generation LLM
        self.llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)
        # Initialize the embedding LLM (using the post-2026 model!)
        self.embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
        self.vectorstore = None
```

- Triggers `.env` parsing and sets up a standard, clean runtime logging output.
- Sets up a secure RAG Engine object. Validates keys upon initialization, creates the Gemini textual LLM (with `temperature=0` so it acts strictly factually), and sets up the active text embedding layer.

### 3. Ingesting Documents (Chunking & Storing)

```python
    def ingest_documents(self, texts: List[str]):
        if not texts: return

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        splits = text_splitter.create_documents(texts)

        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            collection_name="security_knowledge_base"
        )
```

- To ensure large documents can be accurately contextualized, `RecursiveCharacterTextSplitter` breaks texts into 1000-character segments. The `chunk_overlap=100` safeguard ensures we don't accidentally cut off half of a sentence at the split line.
- The texts are passed directly through our `self.embeddings` into our local Chroma vector database to be converted into vectorized math and stored.

### 4. Querying our Knowledge Base (LCEL Generation)

```python
    def get_answer(self, question: str) -> str:
        # Prompt template definition...
        template = """You are a Senior Security Analyst. Use the following context to answer the question... Context: {context} \n Question: {question}"""
        prompt = ChatPromptTemplate.from_template(template)

        # Set Chroma to fetch the top 3 most relevant chunked paragraphs
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

        # LangChain Expression Language (LCEL) execution flow:
        chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain.invoke(question)
```

This demonstrates the absolute power of LCEL notation. It pipelines the data logically:

1. `{"context": retriever, "question": RunnablePassthrough()}`: Intercepts the passed `question`, runs it through our database tool to retrieve relevant context chunks, and pipes both forward.
2. `| prompt`: Dynamically injects context and query into the structured security analyst string.
3. `| self.llm`: Pushes the massive synthesized payload to Google's Gemini generation endpoint.
4. `| StrOutputParser()`: Extracts just the final string response out of the massive API response JSON packet so it's clean and readable securely.
