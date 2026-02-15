import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

index = faiss.read_index(os.path.join(BASE_DIR, "rag_index.faiss"))

with open(os.path.join(BASE_DIR, "rag_metadata.json"), "r") as f:
    knowledge = json.load(f)

model = SentenceTransformer("all-MiniLM-L6-v2")


def rag_search(query, threshold=1.5):

    query_vector = model.encode([query])
    query_vector = np.array(query_vector).astype("float32")

    distances, indices = index.search(query_vector, k=1)

    if distances[0][0] < threshold:
        return knowledge[indices[0][0]]

    return None
