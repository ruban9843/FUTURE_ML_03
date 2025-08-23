# groq_test.py
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load API key from .env
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

# Initialize LLM
llm = ChatGroq(
    api_key=api_key,
    model_name="llama3-8b-8192",  # lighter model for quick test
    temperature=0.2,
)

# Test basic prompt
response = llm.invoke("Say hello in one line")
print("✅ Response:", response)
