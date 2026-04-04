import os
import logging
from typing import List, Optional, Union
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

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
        self.loader = PyPDFLoader("mitigate_owasp_top_10.pdf")
        self.pages = self.loader.load_and_split()
        logger.info(f"Loaded {len(self.pages)} pages from the PDF.")


    def ingest_documents(self, documents: Union[List[str], List[Document]]):
        """Splits and indexes documents with metadata-preservation (page numbers)."""
        if not documents:
            logger.warning("No documents provided for ingestion.")
            return

        try:
            # First Principle: Consistent chunking for semantic integrity
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            
            # Preserve metadata if incoming data is a list of Document objects
            if isinstance(documents[0], str):
                splits = text_splitter.create_documents(documents)
            else:
                splits = text_splitter.split_documents(documents)
            
            self.vectorstore = Chroma.from_documents(
                documents=splits, 
                embedding=self.embeddings,
                collection_name="security_knowledge_base"
            )
            logger.info(f"Successfully indexed {len(splits)} document chunks.")
        except Exception as e:
            logger.error(f"Failed to ingest documents: {str(e)}")
            raise

    def summarize_document(self) -> str:
        """Generates a high-level summary of the entire loaded PDF using Gemini's large context."""
        if not self.pages:
            return "Error: No PDF pages loaded to summarize."

        # Define Summarization Prompt
        template = """You are a Senior Security Analyst. Provide a concise but comprehensive summary of the following security documentation. 
        Focus on key vulnerabilities, mitigation strategies, and high-level architecture discussed.
        
        Text: {text}
        """
        prompt = ChatPromptTemplate.from_template(template)
        
        # We can pass all pages at once because Gemini has a huge context window
        full_text = "\n\n".join([page.page_content for page in self.pages])
        
        chain = prompt | self.llm | StrOutputParser()
        
        try:
            logger.info("Generating document summary...")
            return chain.invoke({"text": full_text})
        except Exception as e:
            logger.error(f"Summarization failed: {str(e)}")
            return "Failed to generate document summary."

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
    
    # 1. Summarization First (Read from PDF first)
    document_summary = engine.summarize_document()
    print(f"\nDOCUMENT SUMMARY:\n{document_summary}")

    # 2. RAG Ingestion
    engine.ingest_documents(engine.pages)

    # 3. Specific Querying
    test_query = "Highest Damage OWASP Top 10 Vulnerabilities?"
    print(f"\nQUERY: {test_query}")
    print(f"RESPONSE: {engine.get_answer(test_query)}")