1. System Overview

The BFSI AI Assistant is a fully local AI-powered customer support system designed for banking, financial services, and insurance (BFSI) queries.

The system uses a hybrid architecture combining:
• Dataset Similarity Search (Primary Layer)
• Local Small Language Model (TinyLlama)
• Retrieval-Augmented Generation (RAG) Layer
• Guardrails for safety and compliance
The assistant runs entirely locally and does not rely on external APIs.

2. System Architecture

Pipeline flow:

User Query
   ↓
Guardrails Layer
   ↓
Dataset Similarity Search (FAISS)
   ↓
If no match →
Local Small Language Model (TinyLlama)
   ↓
If knowledge query →
RAG Retrieval Layer
   ↓
Final Response

3. Components Description
3.1 Dataset Layer (Primary Layer)

Location:

data/bfsi_alpaca_dataset_300_demo.json
vector_db/bfsi_index.faiss
vector_db/bfsi_metadata.json


Description:
The dataset contains Alpaca-formatted BFSI conversations:
Instruction
Input
Output


Example:

Instruction: What is EMI?
Output: EMI is the fixed monthly payment made towards a loan.


The dataset is converted into vector embeddings using SentenceTransformers.
FAISS is used for similarity search.

Purpose:

• Fast response
• Accurate response
• No hallucination
• Primary response layer

3.2 FAISS Vector Database

Location:
vector_db/bfsi_index.faiss

Description:

FAISS stores vector embeddings of dataset instructions.
Similarity search is performed using cosine similarity.

Purpose:

• Fast semantic search
• Retrieve closest matching response

3.3 Local Small Language Model (SLM)

Location:
models/slm_engine.py
models/fine_tuned_tinyllama/


Model Used:
TinyLlama

Purpose:
Generate responses when dataset match is not found.

Benefits:

• Runs locally
• No internet required
• Private and secure
• Fast inference

3.4 RAG Layer (Knowledge Retrieval)

Location:
rag/
rag_engine.py
knowledge.txt
rag_index.faiss


Description:

RAG retrieves knowledge from structured BFSI knowledge base.

Used for:

• Interest rate explanation
• Loan policy explanation
• Financial definitions

Purpose:

Improve factual correctness.

3.5 Guardrails Layer

Location:
core/guardrails.py

Purpose:

Prevent unsafe and sensitive responses.
Blocks queries like:

Account number requests
PIN requests
OTP requests
Sensitive financial data


Ensures compliance with BFSI safety requirements.

4. Response Routing Logic

Priority order:

Tier 1: Dataset Similarity Search
Tier 2: Local TinyLlama SLM
Tier 3: RAG Knowledge Retrieval


Logic:
If dataset match found → return dataset response
Else use TinyLlama
If knowledge query → use RAG

5. Embedding Model

Model:

sentence-transformers/all-MiniLM-L6-v2


Used for:

• Dataset embeddings
• Similarity search
• Guardrails detection

6. User Interface

Location:

ui/app.py


Framework:

Streamlit

Features:

• User query input
• Assistant response display
• Response source indicator
• System status display

7. Backend API

Location:
api/main.py


Framework:

FastAPI

Purpose:

Handle user query requests and route to assistant logic.

8. Safety and Compliance

Implemented protections:

• Sensitive query blocking
• No hallucinated financial numbers
• No fake policies
• No personal data exposure

9. Technologies Used

Programming Language:

Python

Libraries:

FAISS
SentenceTransformers
Transformers
TinyLlama
FastAPI
Streamlit
NumPy

10. Future Improvements

Possible enhancements:

• Fine-tuning TinyLlama on BFSI dataset using LoRA
• Add evaluation using DeepEval or RAGAS
• Improve guardrails using classification model
• Add conversation memory
• Improve RAG knowledge base

11. Conclusion

The BFSI AI Assistant is a fully local, safe, and scalable AI system designed for banking customer support.
It combines dataset similarity search, local language models, and retrieval-based knowledge systems to provide accurate and compliant responses.