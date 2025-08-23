import os
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq

# Step 1: Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("❌ GROQ_API_KEY not found. Make sure it's in your .env file.")

# Step 2: Load the LLM
def load_llm():
    return ChatGroq(
        model_name="llama3-70b-8192",
        temperature=0,
        api_key=GROQ_API_KEY
    )

# Step 3: Custom Prompt Template
CUSTOM_PROMPT_TEMPLATE = """
Use only the information below to answer the question.
If you don't know, say you don't know. Do not guess.

Context: {context}
Question: {question}

If the user greets you (hi, hello), respond with a greeting.

Answer:
"""

def set_custom_prompt(template):
    return PromptTemplate(template=template, input_variables=["context", "question"])

# Step 4: Load the vector DB
DB_FAISS_PATH = "vectorstore/db_faiss"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)

# Step 5: Create the QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=load_llm(),
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={'k': 3}),
    return_source_documents=False,
    chain_type_kwargs={'prompt': set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)}
)

# Step 6: Run
query = input("🧠 Write your query here: ")
response = qa_chain.invoke({"query": query})
print("🤖 RESULT:", response["result"])
