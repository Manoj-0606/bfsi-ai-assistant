import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load knowledge file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
knowledge_path = os.path.join(BASE_DIR, "knowledge.txt")

with open(knowledge_path, "r", encoding="utf-8") as f:
    knowledge_chunks = [line.strip() for line in f if line.strip()]

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create embeddings
embeddings = model.encode(knowledge_chunks)
embeddings = np.array(embeddings).astype("float32")

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save index
faiss.write_index(index, os.path.join(BASE_DIR, "rag_index.faiss"))

# Save metadata
import json
with open(os.path.join(BASE_DIR, "rag_metadata.json"), "w") as f:
    json.dump(knowledge_chunks, f, indent=2)

print("RAG index built successfully")
