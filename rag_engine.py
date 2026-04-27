import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
import pymupdf4llm
import base64

@st.cache_resource
def get_embeddings_model():
    return FastEmbedEmbeddings()

class AuditRAGEngine:
    def __init__(self, groq_api_key):
        self.groq_api_key = groq_api_key
        # Initialize Embeddings (Local FastEmbed model for much faster CPU processing)
        self.embeddings = get_embeddings_model()
        # Initialize LLM
        self.llm = ChatGroq(api_key=groq_api_key, model_name="llama-3.3-70b-versatile", temperature=0)
        self.vector_store = None
        
    def process_documents(self, file_info_list, file_hash):
        """Loads and chunks multiple PDF documents, with persistent caching."""
        cache_dir = f"faiss_cache_{file_hash}"
        
        # Check if we already have the embeddings cached locally
        if os.path.exists(cache_dir):
            self.vector_store = FAISS.load_local(cache_dir, self.embeddings, allow_dangerous_deserialization=True)
            return self.vector_store.index.ntotal
            
        all_docs = []
        for file_info in file_info_list:
            # Use PyMuPDF4LLM for advanced Markdown table & text extraction
            md_text = pymupdf4llm.to_markdown(file_info["path"])
            
            document = Document(
                page_content=md_text,
                metadata={"source": file_info["name"]}
            )
            all_docs.append(document)
        
        # Split into clauses/paragraphs to preserve legal context
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        chunks = text_splitter.split_documents(all_docs)
        
        if not chunks:
            st.error("Failed to extract any text or visual data from the document. Please check API rate limits or try standard extraction.")
            return 0
        
        # Create an in-memory FAISS vector store for the uploaded documents
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        
        # Save locally for future use
        self.vector_store.save_local(cache_dir)
        
        return len(chunks)

    def analyze_risks(self):
        """Pre-canned system prompt to extract standard financial & compliance risks."""
        if not self.vector_store:
            return "No document loaded."
            
        system_prompt = (
            "You are an expert Big4 Financial Auditor and Legal Compliance Officer. "
            "Your task is to analyze the provided excerpts from one or more documents and rigorously identify: "
            "1. **Financial Risk Clauses** (e.g., hidden liabilities, unusual payment terms, severe penalties) "
            "2. **Missing or Ambiguous Clauses** (e.g., lack of termination rights, missing indemnity, vague jurisdictions) "
            "3. **Compliance Issues** (e.g., non-compliance with standard regulations) "
            "4. **Cross-Document Discrepancies** (if multiple documents are provided, e.g., conflicts between an MSA and an SOW). "
            "Provide the analysis in a highly structured format with bullet points and bold headings. "
            "For every risk found, YOU MUST state exactly which document it comes from (using the 'source' metadata) and quote the relevant snippet. "
            "If no risks are found in the excerpts, state that clearly.\n\n"
            "Context: {context}"
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "Analyze the document for financial and compliance risks.")
        ])
        
        # Retrieve the most relevant chunks based on our query
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 8})
        question_answer_chain = create_stuff_documents_chain(self.llm, prompt)
        chain = create_retrieval_chain(retriever, question_answer_chain)
        
        response = chain.invoke({"input": "What are the financial risks, missing clauses, and compliance issues in this document?"})
        return response["answer"]
        
    def query_document(self, query):
        """Allows custom auditor queries on the document (Chatbot style)."""
        if not self.vector_store:
            return "No document loaded."
            
        system_prompt = (
            "You are an expert Big4 Auditor. Please answer the following question based ONLY on the provided context. "
            "If the answer requires comparing multiple documents, explicitly state the differences. "
            "ALWAYS cite the specific document name (from the source metadata) for every claim you make. "
            "If the answer is not contained in the context, explicitly state 'I cannot find this information in the documents to ensure 100% accuracy.'\n\n"
            "Context: {context}"
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}")
        ])
        
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 5})
        question_answer_chain = create_stuff_documents_chain(self.llm, prompt)
        chain = create_retrieval_chain(retriever, question_answer_chain)
        
        response = chain.invoke({"input": query})
        return response["answer"]
        
    def process_chart_image(self, image_bytes, image_name):
        """Processes a single chart image via Vision AI and adds it to the existing vector store."""
        if not self.vector_store:
            raise ValueError("Please upload and process the main PDF document first before adding specific charts.")
            
        base64_image = base64.b64encode(image_bytes).decode('utf-8')
        vision_llm = ChatGroq(api_key=self.groq_api_key, model_name="meta-llama/llama-4-scout-17b-16e-instruct", temperature=0)
        
        message = HumanMessage(
            content=[
                {"type": "text", "text": "This is a chart or graph from a financial/audit document. Extract all text and numbers. Describe the chart in extreme detail, including all axes, legends, trends, and exact numerical values shown for each category/bar."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
            ]
        )
        
        try:
            response = vision_llm.invoke([message])
            extracted_text = response.content
            
            # Add to existing vector store
            document = Document(
                page_content=f"--- CHART DATA ---\n{extracted_text}",
                metadata={"source": f"Chart Snippet: {image_name}"}
            )
            
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = text_splitter.split_documents([document])
            
            self.vector_store.add_documents(chunks)
            # Re-save the updated local cache just in case
            # Note: We won't re-save the cache dir here to avoid mutating the original document's clean cache,
            # this chart is injected into the in-memory session only for this run.
            
            return extracted_text
        except Exception as e:
            raise Exception(f"Vision AI failed: {str(e)}")
