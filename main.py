# from langchain_core.output_parsers import JsonOutputParser
# from langchain_core.prompts import PromptTemplate
# from langchain_groq import ChatGroq
# from dotenv import load_dotenv
#
# load_dotenv(verbose=True)
# #1. Initialize the LLM
# model = ChatGroq(model="llama-3.3-70b-versatile")
#
# # 2. Set up the Output Parser (we want JSON back)
# parser = JsonOutputParser()
#
# # 3. Create a Prompt and inject the parser's strict format instructions
# prompt = PromptTemplate(
#     template="Answer the user query.\n{format_instructions}\n{query}",
#     input_variables=["query"],
#     # This automatically tells the LLM EXACTLY how to structure the JSON
#     partial_variables={"format_instructions": parser.get_format_instructions()},
# )
#
# # 4. Chain them together: Prompt -> Model -> Parser
# chain = prompt | model | parser
#
# # 5. Run it!
# result = chain.invoke({"query": "Tell me about the book 'To Kill a Mockingbird'. Include the title and author."})
#
# # 6. Look at the result
# print(result)
# print(type(result)) # This will output: <class 'dict'>
#
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate(
    template="My name is {name} and I am {age} years old.",
    input_variables=["name", "age"]
)

result = prompt.invoke({
    "name": "Devendra",
    "age": 21
})

print(result)