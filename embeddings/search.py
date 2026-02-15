import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import os

print("Starting BFSI similarity search...")

# Safe base path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load index
index_path = os.path.join(BASE_DIR, "..", "vector_db", "bfsi_index.faiss")

print("Loading index from:", index_path)

index = faiss.read_index(index_path)

# Load metadata
metadata_path = os.path.join(BASE_DIR, "..", "vector_db", "bfsi_metadata.json")

with open(metadata_path, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Loaded metadata with {len(data)} entries")

# Load embedding model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Interactive loop
while True:

    query = input("\nEnter your BFSI query (or type 'exit'): ")

    if query.lower() == "exit":
        break

    # Encode query
    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    # Search FAISS
    distances, indices = index.search(query_embedding, k=1)

    best_match = indices[0][0]

    response = data[best_match]["output"]

    print("\nAssistant Response:")
    print(response)
