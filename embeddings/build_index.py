import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# Path Configuration

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "..",
    "data",
    "bfsi_alpaca_dataset_300_demo.json"
)

VECTOR_DB_DIR = os.path.join(
    BASE_DIR,
    "..",
    "vector_db"
)

INDEX_PATH = os.path.join(
    VECTOR_DB_DIR,
    "bfsi_index.faiss"
)

METADATA_PATH = os.path.join(
    VECTOR_DB_DIR,
    "bfsi_metadata.json"
)

# Loading Dataset

print("\nLoading BFSI dataset...")

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    dataset = json.load(f)

instructions = [item["instruction"] for item in dataset]

print(f"Total samples loaded: {len(instructions)}")

# Load Embedding Model

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Generate Embeddings

print("\nGenerating embeddings...")

embeddings = embedding_model.encode(
    instructions,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=True
)

embeddings = embeddings.astype("float32")

print("Embedding shape:", embeddings.shape)

# Create FAISS Index (Cosine Similarity)

print("\nBuilding FAISS index using cosine similarity...")

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)

print(f"Total vectors indexed: {index.ntotal}")


# Save Index and Metadata

print("\nSaving index and metadata...")

os.makedirs(VECTOR_DB_DIR, exist_ok=True)

faiss.write_index(index, INDEX_PATH)

with open(METADATA_PATH, "w", encoding="utf-8") as f:
    json.dump(dataset, f, indent=2, ensure_ascii=False)


print("\nFAISS index successfully built!")
print("Index location:", INDEX_PATH)
print("Metadata location:", METADATA_PATH)
