import os
import chainlit as cl
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv(verbose=True)

PATH = "/home/deven/Projects/RAG/multipdf_agent/multipdf/data"
PERSIST_DIR = "/home/deven/Projects/RAG/multipdf_agent/multipdf/chroma_db"


# Cache the heavy resource loading to guarantee the backend boots instantly per user
@cl.cache
def initialize_vector_store():
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    if os.path.exists(PERSIST_DIR) and len(os.listdir(PERSIST_DIR)) > 0:
        return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)

    documents = []
    if os.path.exists(PATH):
        for filename in os.listdir(PATH):
            if filename.endswith(".pdf"):
                full_path = os.path.join(PATH, filename)
                loader = PyPDFLoader(full_path)
                documents.extend(loader.load())
    else:
        raise FileNotFoundError(f"Source path {PATH} not found.")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR
    )


# Executed once when a user opens a new browser chat session
@cl.on_chat_start
async def factory():
    vector_store = initialize_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.3,
        groq_api_key=os.environ.get("GROQ_API_KEY"),
        streaming=True  # Crucial for professional typing layout
    )

    prompt = ChatPromptTemplate.from_template(
        """You are a professional Enterprise AI Assistant. Answer the question comprehensively using only the context.

        Context:
        {context}

        Question: 
        {question}

        Answer:"""
    )

    parser = StrOutputParser()

    # Build the run chain
    chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm
            | parser
    )

    # Store the configured chain in the individual user session context
    cl.user_session.set("runnable_chain", chain)


# Executed every time a user hits send or submits text
@cl.on_message
async def main(message: cl.Message):
    # Retrieve the stateful chain bound to this specific session
    chain = cl.user_session.get("runnable_chain")

    # Initialize the professional empty message card ready to receive real-time streams
    msg = cl.Message(content="")

    # Asynchronously pull character blocks over the wire directly from Groq
    async for chunk in chain.astream(message.content):
        await msg.stream_token(chunk)

    await msg.send()
