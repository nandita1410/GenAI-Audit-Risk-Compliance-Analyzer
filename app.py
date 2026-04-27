import streamlit as st
import os
import tempfile
import hashlib
import io
from docx import Document
from rag_engine import AuditRAGEngine

def create_word_docx(report_text):
    doc = Document()
    doc.add_heading('AI Audit Risk & Compliance Report', 0)
    for line in report_text.split('\n'):
        doc.add_paragraph(line)
    
    bio = io.BytesIO()
    doc.save(bio)
    return bio.getvalue()

# Setup page aesthetics
st.set_page_config(page_title="AI Audit Risk Analyzer", layout="wide", page_icon="💼")

st.title("💼 GenAI Audit Risk & Compliance Analyzer")
st.markdown("Automate document review, extract financial risks, and flag missing clauses from 1000s of pages in seconds.")

# Setup API Key securely from Streamlit Secrets or Environment Variables
try:
    
    groq_api_key = st.secrets["GROQ_API_KEY"]
except KeyError:
    groq_api_key = os.environ.get("GROQ_API_KEY")

# Sidebar Navigation & Settings
with st.sidebar:
    st.header("⚙️ Configuration")
    if groq_api_key:
        st.success("API Key loaded securely.")
    else:
        st.error("API Key not found in secrets!")
        
    st.divider()
    st.markdown("### 📈 Human-in-the-Loop Chart Analysis")
    st.markdown("Got a complex chart? Snip it and upload it here to inject its numerical data directly into the AI's knowledge base.")
    chart_file = st.file_uploader("Upload Chart Screenshot", type=["png", "jpg", "jpeg"])
    
    if chart_file is not None:
        if "engine" not in st.session_state:
            st.warning("Please upload the main PDF document first.")
        elif st.session_state.get("processed_chart") != chart_file.name:
            with st.spinner("Extracting visual data via Groq Vision API..."):
                try:
                    extracted = st.session_state.engine.process_chart_image(chart_file.getvalue(), chart_file.name)
                    st.session_state.processed_chart = chart_file.name
                    st.session_state.chart_extraction = extracted
                    st.success("✅ Chart data injected into the knowledge base!")
                except Exception as e:
                    st.error(f"Failed to process chart: {e}")
        
        if "chart_extraction" in st.session_state:
            with st.expander("View Extracted Chart Data"):
                st.markdown(st.session_state.chart_extraction)

    st.divider()
    st.markdown("### How to use:")
    st.markdown("1. Upload a Contract or Financial Document.\n2. Click **Generate Risk Report**.\n3. Ask specific manual questions.")

if not groq_api_key:
    st.warning("Please configure your GROQ_API_KEY in Streamlit Secrets or environment variables to proceed.")
    st.stop()

# Main File Uploader
uploaded_file = st.file_uploader("Upload Contract / Financial Statement (PDF)", type=["pdf"])

if uploaded_file is not None:
    # Check if we already processed this exact file to avoid re-embedding on every button click
    if "processed_file_name" not in st.session_state or st.session_state.processed_file_name != uploaded_file.name:
        if "risk_report" in st.session_state:
            del st.session_state["risk_report"]
        
        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.md5(file_bytes).hexdigest()
        
        # Save the uploaded file to a temporary location for LangChain to read
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file_bytes)
            tmp_file_path = tmp_file.name

        with st.spinner("Processing document text and generating embeddings (this happens only once)..."):
            # Initialize Engine and Process Document
            engine = AuditRAGEngine(groq_api_key)
            file_info_list = [{"path": tmp_file_path, "name": uploaded_file.name}]
            num_chunks = engine.process_documents(file_info_list, file_hash)
            
            # Cache the engine in session state
            st.session_state.engine = engine
            st.session_state.num_chunks = num_chunks
            st.session_state.processed_file_name = uploaded_file.name
        
        # Clean up the temporary file
        os.remove(tmp_file_path)

    st.success(f"✅ Document successfully parsed into {st.session_state.num_chunks} vector chunks!")
    engine = st.session_state.engine

    st.divider()
    
    col1, col2 = st.columns(2)
    
    # Feature 1: Automated Audit
    with col1:
        st.subheader("🚨 Automated Risk Audit")
        st.markdown("One-click extraction of hidden liabilities and non-compliance.")
        if st.button("Generate Risk Report", use_container_width=True, type="primary"):
            with st.spinner("Analyzing risks, missing clauses, and compliance issues..."):
                st.session_state.risk_report = engine.analyze_risks()
                
        if "risk_report" in st.session_state:
            # Display output cleanly
            st.markdown("### 📊 AI Audit Findings")
            st.markdown(st.session_state.risk_report)
            
            st.markdown("### 📥 Download Report")
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    label="📄 Download as TXT",
                    data=st.session_state.risk_report,
                    file_name="audit_risk_report.txt",
                    mime="text/plain",
                    use_container_width=True
                )
            with dl_col2:
                docx_data = create_word_docx(st.session_state.risk_report)
                st.download_button(
                    label="📝 Download as Word",
                    data=docx_data,
                    file_name="audit_risk_report.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True
                )
                
    # Feature 2: Custom Querying
    with col2:
        st.subheader("💬 Query Specific Details")
        st.markdown("Ask natural language questions about the document.")
        custom_query = st.text_input("E.g., What are the terms of contract termination?")
        if st.button("Search Document", use_container_width=True) and custom_query:
            with st.spinner("Searching vector store..."):
                answer = engine.query_document(custom_query)
                st.info(answer)
