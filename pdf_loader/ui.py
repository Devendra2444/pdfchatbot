import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import streamlit as st
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
import tempfile

load_dotenv()

st.set_page_config(page_title="PDF RAG Chatbot", layout="centered")
st.title("PDF RAG Chatbot")
st.markdown("Upload a PDF and ask questions about its content.")

# ---- SIDEBAR: PDF UPLOAD ----
with st.sidebar:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        st.success(f"Loaded: {uploaded_file.name}")

        if st.button("Process PDF", type="primary"):
            st.session_state["pdf_path"] = tmp_path
            st.session_state["pdf_processed"] = True
            st.session_state.messages = []
            st.rerun()
    else:
        st.info("Upload a PDF to get started.")

# ---- PROCESS PDF (cached) ----
@st.cache_resource(show_spinner=False)
def process_pdf(file_path: str):
    with st.spinner("Loading PDF..."):
        loader = PyPDFLoader(file_path)
        documents = loader.load()

    with st.spinner("Splitting into chunks..."):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = splitter.split_documents(documents)

    with st.spinner("Creating embeddings..."):
        embedding = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embedding,
        )

    return vector_store.as_retriever()

@st.cache_resource(show_spinner=False)
def load_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
    )

# ---- CHAT INTERFACE ----
if st.session_state.get("pdf_processed"):
    retriever = process_pdf(st.session_state["pdf_path"])
    llm = load_llm()

    prompt = ChatPromptTemplate.from_template("""you are most intelligent AI Assistant.
context:{context}

questions:{question}""")

    chain = prompt | llm | StrOutputParser()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a question about the PDF...")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching PDF..."):
                docs = retriever.invoke(question)
                context = "\n\n".join(doc.page_content for doc in docs)
                answer = chain.invoke({
                    "context": context,
                    "question": question,
                })
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})

else:
    st.info("Upload a PDF in the sidebar and click **Process PDF** to start chatting.")