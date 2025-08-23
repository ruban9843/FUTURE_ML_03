# test_env.py
import os
from dotenv import load_dotenv

#hello
load_dotenv()
print("GROQ_API_KEY from .env is:")
print(os.environ.get("GROQ_API_KEY"))
