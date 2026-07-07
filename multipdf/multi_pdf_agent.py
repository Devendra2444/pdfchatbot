import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import RunnablePassthrough

load_dotenv(verbose=True)

path = "/home/deven/Projects/RAG/multipdf_agent/multipdf/data"
documents = []

if os.path.exists(path):
    for filename in os.listdir(path):
        if filename.endswith(".pdf"):
            full_path = os.path.join(path, filename)
            loader = PyPDFLoader(full_path)
            documents.extend(loader.load())
else:
    raise FileNotFoundError(f"The directory path {path} does not exist.")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

vector_store = Chroma.from_documents(documents=chunks, embedding=embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,
    groq_api_key=os.environ.get("GROQ_API_KEY")
)

prompt = ChatPromptTemplate.from_template(
    """You are a helpful AI assistant. Answer the question based strictly on the context provided.

    Context:
    {context}

    Question: 
    {question}

    Answer:"""
)

parser = StrOutputParser()

chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | parser
)

user_query = "what is machine learning?"
ans = chain.invoke(user_query)

print(ans)
