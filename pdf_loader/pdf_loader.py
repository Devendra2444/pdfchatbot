import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os

# Load GROQ_API_KEY from .env file into environment variables
load_dotenv(verbose=True)

# ---- 1. LOAD PDF ----
# Ask user for a PDF path, fallback to "sample.pdf" if nothing typed
pdf_path = input("Enter PDF path: ").strip() or "sample.pdf"
loader = PyPDFLoader(pdf_path)       # LangChain's PDF loader
documents = loader.load()            # returns list of Document objects (one per page)

# ---- 2. SPLIT INTO CHUNKS ----
# PDF pages are often too large for LLM context windows, so we split them
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,    # target size per chunk (characters)
    chunk_overlap=200   # overlap between chunks — preserves context at boundaries
)
chunks = splitter.split_documents(documents)

# ---- 3. EMBED & STORE IN VECTOR DATABASE ----
# Convert text chunks into vector embeddings using a lightweight Sentence-Transformer model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Store embeddings + original text in a Chroma vector DB (in-memory by default)
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
)

# ---- 4. CREATE RETRIEVER ----
# The retriever searches the vector store for chunks most relevant to a question
retriever = vector_store.as_retriever()

# ---- 5. SET UP LLM ----
# Groq hosts open-weight models at fast inference speeds
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
)

# ---- 6. BUILD PROMPT + CHAIN ----
# Instruction template: the LLM sees retrieved context + user question
prompt = ChatPromptTemplate.from_template("""You are AI Assistant.
context:{context}

questions:{question}""")

# Convert LLM's raw text response into a Python string
parser = StrOutputParser()

# LCEL chain: pipe the prompt into the LLM, then parse the output
chain = prompt | llm | parser

# ---- 7. Q&A LOOP ----
while True:
    question = input("\nAsk: ")
    if question == "exit":
        break
    try:
        # Retrieve the most relevant chunks from the vector store
        docs = retriever.invoke(question)
        # Join all retrieved chunk texts into a single context string
        context = "\n\n".join(doc.page_content for doc in docs)

        # Run the chain: fill prompt template → LLM → parse output
        answery/ = chain.invoke({
            "context": context,
            "question": question,
        })
        print("\nAnswer:\n")
        print(answer)
    except Exception as e:
        print(f"\nError: {e}")