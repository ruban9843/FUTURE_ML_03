# 🤖 Customer Support Chatbot

This project is an AI-powered Customer Support Chatbot built with **LangChain**, **Groq LLM (LLaMA3)**, and **Streamlit**. It uses a custom vector database (FAISS) to retrieve context-specific answers from documentation.

---

## 🔧 Features

- 💬 Chatbot UI with Streamlit
- 🧠 Vector memory using HuggingFace + FAISS
- ⚡ LLaMA3-70B via Groq API
- 🎨 Stylish UI with chat bubbles and branding
- 🗂️ Retrieval-Augmented Generation (RAG)
- 🚀 Fast & contextual answers from documentation

---

## 📦 Tech Stack

- `Python`
- `LangChain`, `HuggingFaceEmbeddings`, `Groq`, `FAISS`
- `Streamlit` for frontend
- `.env` for API key management

---

## 📁 Folder Structure

```

FUTURE\_ML/
│
├── chatbot.py                  # Chatbot Streamlit UI
├── create\_memory\_for\_llm.py   # Create vector DB from docs
├── connect\_memory\_with\_llm.py # LLM + vector DB integration
├── intent\_generation.py       # Optional intent generator
├── test\_env.py                # Test .env key
├── vectorstore/               # Saved FAISS vector DB
├── logo.png                   # Logo for branding
├── requirements.txt           # Dependencies
├── .env                       # API key (not committed)
└── README.md

````

---

## 🧪 Usage

### 1. Install Requirements

```bash
pip install -r requirements.txt
````

### 2. Set your Groq API Key in `.env`

```env
GROQ_API_KEY=gsk_YourKeyHere
```

### 3. Generate Intentand Create Vector DB

```bash
python intent_generation.py
python create_memory_for_llm.py
python connect_memory_with_llm.py
```

### 4. Run Chatbot

```bash
streamlit run chatbot.py
```

---

## 📸 Demo

![Demo UI](dashboard.png)

---

## 📌 Credits

Built with ❤️ by [Yasser](https://github.com/yasser0311)
Powered by LangChain + Groq + Streamlit

````

---

## ✅ `.gitignore`

Create a `.gitignore` file to avoid pushing sensitive or unnecessary files:

```gitignore
# Python
__pycache__/
*.pyc
*.pyo
*.pyd
.venv/
env/
venv/

# VSCode
.vscode/

# OS
.DS_Store
Thumbs.db

# Environment Variables
.env

# FAISS vector DB
vectorstore/
````

---

