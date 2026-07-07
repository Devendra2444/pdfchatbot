import os
import warnings

from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

warnings.filterwarnings("ignore", category=DeprecationWarning)


def main():

    print("=" * 60)
    print("TEXT FILE RAG CHATBOT")
    print("=" * 60)

    # Load Environment Variables
    print("\nLoading environment variables...")
    load_dotenv()

    # Load Document
    print("Loading text file...")

    loader = TextLoader(
        "football.txt",
        encoding="utf-8"
    )

    documents = loader.load()

    print(f"Loaded {len(documents)} document(s).")

    # Split Documents
    print("Splitting document into chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    # Embedding Model
    print("Loading embedding model...")

    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Vector Store
    print("Creating vector database...")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding
    )

    # Retriever
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    # LLM
    print("Loading LLM...")

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY")
    )

    # Prompt
    prompt = ChatPromptTemplate.from_template(
        """
You are a helpful AI assistant.

Answer the question ONLY using the provided context.

If the answer is not present in the context, reply:

"I couldn't find the answer in the document."

Context:
{context}

Question:
{question}
"""
    )


    # Parser

    parser = StrOutputParser()


    # Chain

    chain = prompt | llm | parser

    print("\n")
    print("=" * 60)
    print("RAG Chatbot Ready!")
    print("Type 'exit' to quit.")
    print("=" * 60)


    # Chat Loop

    while True:

        question = input("\nAsk: ").strip()

        if question.lower() == "exit":
            print("\nGoodbye!")
            break

        try:

            # Retrieve relevant chunks
            docs = retriever.invoke(question)

            context = "\n\n".join(
                doc.page_content
                for doc in docs
            )

            # Generate answer
            answer = chain.invoke(
                {
                    "context": context,
                    "question": question
                }
            )

            print("\nAnswer:\n")
            print(answer)

        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()