import os
import logging
from typing import List, Optional
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    # Google's standard embedding model
    return GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

# We want to save our database inside a local folder (e.g., ./chroma_invoice_db) 
# so it persists on disk.

def get_vectorstore(persist_directory: str = "./chroma_invoice_db") -> Chroma:
    """Loads an existing Chroma vectorstore or creates a new one."""
    embeddings = get_embeddings()
    vectorstore = Chroma(
        collection_name="invoice_knowledge_base",
        embedding_function=embeddings,
        persist_directory=persist_directory
    )
    return vectorstore

# A quick helper to add new chunked pages to the DB:

def add_documents(vectorstore: Chroma, documents: List[Document]):
    """Adds chunks to the vectorstore and logs the operation."""
    if not documents:
        raise ValueError("No documents to add")

    vectorstore.add_documents(documents)
    logging.info(f"Successfully indexed {len(documents)} new chunks into Chroma.")

def get_retriever(vectorstore: Chroma, source_file: Optional[str] = None):
    """Returns a retriever. If source_file is provided, limits search to that file."""
    search_kwargs = {"k": 6}  # Retrieve top 6 chunks for rich invoice context
    
    if source_file:
        # ChromaDB metadata filter: restrict search to files where page.metadata['source'] == source_file
        search_kwargs["filter"] = {"source": source_file}
        
    return vectorstore.as_retriever(search_kwargs=search_kwargs)
