from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv, find_dotenv
import os

# Load env
load_dotenv(find_dotenv())

DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstore/db_faiss"

print("[1] Loading documents...")
loader = DirectoryLoader(DATA_PATH, glob='*.json', loader_cls=TextLoader)
documents = loader.load()
print(f"[1] Loaded {len(documents)} documents.")

print("[2] Splitting into chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
text_chunks = text_splitter.split_documents(documents)
print(f"[2] Created {len(text_chunks)} text chunks.")

print("[3] Loading embedding model...")
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

print("[4] Creating vector DB...")
db = FAISS.from_documents(text_chunks, embedding_model)

print("[5] Saving vector DB...")
db.save_local(DB_FAISS_PATH)
print("✅ All done! Vector DB saved.")
