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

# --- Configuration & Logging ---
load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SecurityRAGEngine:
    def __init__(self, model_name: str = "gemini-3.1-flash-lite-preview"):
        self.api_key = os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            logger.error("GOOGLE_API_KEY not found in environment variables.")
            raise ValueError("Missing API Key")

        # Initialize Models (Flash-Lite is the cheapest for testing)
        self.llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)
        self.embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
        self.vectorstore = None
        
        logger.info(f"Initialized RAG Engine with {model_name}")

    def ingest_documents(self, texts: List[str]):
        """Splits and indexes documents with edge-case handling for empty inputs."""
        if not texts:
            logger.warning("No documents provided for ingestion.")
            return

        try:
            # First Principle: Consistent chunking for semantic integrity
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            splits = text_splitter.create_documents(texts)
            
            self.vectorstore = Chroma.from_documents(
                documents=splits, 
                embedding=self.embeddings,
                collection_name="security_knowledge_base"
            )
            logger.info(f"Successfully indexed {len(splits)} document chunks.")
        except Exception as e:
            logger.error(f"Failed to ingest documents: {str(e)}")
            raise

    def get_answer(self, question: str) -> str:
        """Retrieves context and generates an answer with a fallback for empty retrieval."""
        if not self.vectorstore:
            return "Error: Knowledge base is empty. Please ingest documents first."

        if not question.strip():
            return "Error: Question cannot be empty."

        # Define RAG Prompt
        template = """You are a Senior Security Analyst. Use the following context to answer the question. 
        If the answer is not in the context, say you don't know based on the provided data.
        
        Context: {context}
        Question: {question}
        """
        prompt = ChatPromptTemplate.from_template(template)

        # Retrieval Chain
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})
        
        chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        try:
            return chain.invoke(question)
        except Exception as e:
            logger.error(f"Inference failed for question '{question}': {str(e)}")
            return "An internal error occurred during generation."

# --- Testing Execution ---
if __name__ == "__main__":
    # Example security documentation
    security_docs = [
        "First Principle: Security is a process, not a product.",
        "Zero Trust Architecture requires explicit verification of every access request.",
        "Input validation is the first line of defense against injection attacks."
    ]

    engine = SecurityRAGEngine()
    
    # 1. Test Ingestion
    engine.ingest_documents(security_docs)

    # 2. Test Query
    test_query = "What is the requirement for Zero Trust?"
    print(f"\nQUERY: {test_query}")
    print(f"RESPONSE: {engine.get_answer(test_query)}")