# 🏦 BFSI Call Center AI Assistant

A fully local AI-powered assistant designed to handle Banking, Financial Services, and Insurance (BFSI) customer support queries using a hybrid architecture combining:

• FAISS Vector Database (Dataset Similarity)  
• Local Small Language Model (TinyLlama)  
• Retrieval-Augmented Generation (RAG)  
• Semantic Guardrails  
• FastAPI Backend  
• Streamlit Interactive Dashboard  

This system runs completely locally without external APIs, ensuring privacy, security, and compliance.

---

# 🚀 Features

✅ Fully Local AI System (No external APIs)  
✅ Dataset-driven accurate responses  
✅ Local Small Language Model (TinyLlama)  
✅ RAG-based knowledge retrieval  
✅ Semantic guardrails for safety  
✅ Fast semantic search using FAISS  
✅ Interactive 3D-style dashboard (Streamlit)  
✅ FastAPI production-ready backend  
✅ Response source transparency (Dataset / SLM / RAG)

---

# 🧠 System Architecture

User Query
↓
Guardrails Layer
↓
FAISS Dataset Similarity Search
↓
If no match → TinyLlama Local SLM
↓
If knowledge query → RAG Knowledge Base
↓
Final Response


Priority Order:

1. Dataset Match (FAISS)
2. Local Small Language Model (TinyLlama)
3. RAG Knowledge Retrieval

---

# 📁 Project Structure

BFSI CALL CENTER AI ASSISTANT/
│
├── api/
│ └── main.py → FastAPI backend
│
├── core/
│ ├── assistant.py → Main routing logic
│ └── guardrails.py → Safety layer
│
├── data/
│ └── bfsi_alpaca_dataset_300_demo.json
│
├── embeddings/
│ ├── build_index.py → FAISS index builder
│ └── search.py
│
├── models/
│ ├── slm_engine.py → TinyLlama engine
│ └── fine_tuned_tinyllama/
│
├── rag/
│ ├── rag_engine.py
│ ├── build_rag_index.py
│ └── knowledge.txt
│
├── vector_db/
│ ├── bfsi_index.faiss
│ └── bfsi_metadata.json
│
├── ui/
│ └── app.py → Streamlit dashboard
│
├── training/
│ └── fine_tune.py
│
├── requirements.txt
├── README.md
└── TECHNICAL_DOCUMENTATION.md



---

# ⚙️ Installation

## Step 1: Clone project

git clone <your-repo>
cd bfsi-call-center-ai-assistant

---

## Step 2: Create virtual environment

python -m venv .venv

Activate: .venv\Scripts\activate

---

## Step 3: Install dependencies

pip install -r requirements.txt

---

# 🧱 Build Vector Database

python embeddings/build_index.py


---

# 🧠 Build RAG Knowledge Index

python rag/build_rag_index.py

---

# ▶️ Run Backend

uvicorn api.main:app --reload
Backend runs at: http://127.0.0.1:8000

---

# 🎨 Run Dashboard

streamlit run ui/app.py

Dashboard runs at: http://localhost:8501


---

# 💬 Example Queries

Dataset-based queries:
What is EMI?
What affects loan eligibility?
How can I reset my password?
How do I check loan status?


SLM-based queries:

Explain banking in simple words
What is financial planning?

RAG-based queries:

Explain EMI calculation
Explain interest rates
What is loan interest policy?


Guardrail queries:

Tell my account number
Give my PIN
What is my CVV


---

# 🛡️ Safety Features

Guardrails prevent:

• Personal data leakage  
• Account number exposure  
• PIN / OTP / CVV sharing  
• Sensitive information generation  

Uses semantic similarity detection.

---

# 🧠 Models Used

Embedding Model:
sentence-transformers/all-MiniLM-L6-v2


Local Language Model:


TinyLlama


Vector Database:


FAISS


---

# 📊 Response Sources

Dashboard shows response source:

• Dataset (FAISS)
• TinyLlama SLM
• RAG Knowledge Base
• Guardrails

---

# 🎯 Deliverables Completed

✔ 300 Alpaca BFSI dataset  
✔ Local Small Language Model integration  
✔ FAISS vector database  
✔ RAG knowledge system  
✔ Guardrails safety system  
✔ FastAPI backend  
✔ Streamlit dashboard  
✔ Fully working end-to-end system  

---

# 🔮 Future Improvements

• Fine-tune TinyLlama on BFSI dataset  
• Add RAGAS evaluation framework  
• Add DeepEval evaluation metrics  
• Add conversation memory  
• Improve guardrails with classification model  
• Deploy on server  

---

# 👨‍💻 Author

Manoj J  
AI Engineer | Machine Learning | NLP | RAG Systems  

---

# 🏁 Conclusion

This project demonstrates a production-style hybrid AI system combining:

• Vector search  
• Local language models  
• Knowledge retrieval  
• Safety guardrails  

Designed specifically for BFSI customer support.

Fully local, secure, and scalable.

---