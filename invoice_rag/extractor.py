import os
import logging 
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def load_pdf(file_path: str) -> List[Document]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found at {file_path}")
    logger.info(f"Loading PDF from {file_path}")
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    
    # Override 'source' metadata with just the filename (not full path)
    filename = os.path.basename(file_path)
    for page in pages:
        page.metadata["source"] = filename
        
    logger.info(f"Loaded {len(pages)} pages from {filename}")
    return pages

def split_invoice_documents(documents: List[Document]) -> List[Document]:
    logger.info(f"Splitting {len(documents)} document pages...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=50
    )
    splits = text_splitter.split_documents(documents)
    logger.info(f"Created {len(splits)} document chunks.")
    return splits
