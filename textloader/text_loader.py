from langchain_community.document_loaders import TextLoader
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv(verbose=True)
model=ChatGroq()
prompt = PromptTemplate()


loader = TextLoader('football.txt',encoding='utf-8')

docs = loader.load()
print(len(docs))
print(docs)
print(type(docs[0]))
print(docs[0])

