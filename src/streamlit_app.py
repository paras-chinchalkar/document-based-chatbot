import streamlit as st
import tempfile
import os
import sys
from pathlib import Path

# Add project root to path so 'src' module imports work regardless of where streamlit is run from
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.document_ingestion.document_processing import DocumentProcessor
from src.vectorstore.vectorstore import vectorstore
from src.graph_builder.graph_builder import GraphBuilder
from langchain_groq.chat_models import ChatGroq

st.set_page_config(page_title="RAG Document Search", page_icon="📄", layout="wide")

def initialize_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "graph_builder" not in st.session_state:
        st.session_state.graph_builder = None
    if "processor" not in st.session_state:
        st.session_state.processor = DocumentProcessor()

def process_uploaded_files(uploaded_files, api_key):
    if not api_key:
        st.error("Please enter your Groq API Key.")
        return False
        
    try:
        # Save uploaded files to a temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_paths = []
            for uploaded_file in uploaded_files:
                temp_path = os.path.join(temp_dir, uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                temp_paths.append(temp_path)
            
            with st.spinner("Processing documents..."):
                docs = st.session_state.processor.load_documents(temp_paths)
                chunks = st.session_state.processor.split_documents(docs)
                
                if not chunks:
                    st.error("No extractable content found in documents.")
                    return False
                
                st.session_state.vector_store = vectorstore()
                st.session_state.vector_store.create_retriever(chunks)
                retriever = st.session_state.vector_store.get_retriever()
                
                llm = ChatGroq(model="openai/gpt-oss-120b", api_key=api_key)
                
                st.session_state.graph_builder = GraphBuilder(retriever, llm)
                st.session_state.graph_builder.build()
                st.success("Documents processed and vector store built successfully!")
                return True
    except Exception as e:
        st.error(f"Error processing documents: {str(e)}")
        return False

def main():
    initialize_session_state()
    
    st.title("📄 Document Q&A Agent")
    st.markdown("Ask questions about your documents using LangGraph and Groq!")
    
    with st.sidebar:
        st.header("Configuration")
        api_key = st.text_input("Groq API Key", type="password")
        
        st.header("Document Upload")
        uploaded_files = st.file_uploader(
            "Upload PDF or Text files", 
            type=["pdf", "txt"],
            accept_multiple_files=True
        )
        
        if st.button("Process Documents"):
            if uploaded_files:
                process_uploaded_files(uploaded_files, api_key)
            else:
                st.warning("Please upload at least one document.")
                
    # Chat interface
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
    if prompt := st.chat_input("Ask a question about your documents..."):
        if not st.session_state.graph_builder:
            st.info("Please upload documents and process them first.")
            return
            
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.graph_builder.run(prompt)
                    # Get the answer from the RAGState
                    
                    if "answer" in response and response["answer"]:
                        final_answer = response["answer"]
                    else:
                        final_answer = "I could not find an answer."
                        
                    st.markdown(final_answer)
                    st.session_state.messages.append({"role": "assistant", "content": final_answer})
                    
                    with st.expander("View Source Documents"):
                        for i, doc in enumerate(response.get("retrieved_docs", [])):
                            st.markdown(f"**Source {i+1}**")
                            st.text(doc.page_content[:500] + "...")
                except Exception as e:
                    st.error(f"An error occurred during generation: {str(e)}")

if __name__ == "__main__":
    main()
