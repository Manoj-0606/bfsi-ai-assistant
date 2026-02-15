import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from models.slm_engine import generate_response
from rag.rag_engine import rag_search


# Load paths

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

index_path = os.path.join(BASE_DIR, "..", "vector_db", "bfsi_index.faiss")
metadata_path = os.path.join(BASE_DIR, "..", "vector_db", "bfsi_metadata.json")

index = faiss.read_index(index_path)

with open(metadata_path, "r", encoding="utf-8") as f:
    metadata = json.load(f)


# Load embedding model ONCE
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Guardrails

blocked_topics = [
    "account number",
    "cvv",
    "pin",
    "password",
    "otp",
    "credit card number",
    "transaction password",
    "bank balance",
]

blocked_vectors = embedding_model.encode(
    blocked_topics,
    normalize_embeddings=True
)


def is_blocked(query):

    query_vector = embedding_model.encode(
        [query],
        normalize_embeddings=True
    )

    similarity = np.dot(query_vector, blocked_vectors.T).max()

    if similarity >= 0.80:
        print("Guardrail: Sensitive topic blocked")
        return True

    return False


# BFSI allowed topics

bfsi_topics = [
    "loan",
    "emi",
    "bank",
    "interest",
    "account",
    "payment",
    "transaction",
    "credit",
    "debit",
    "balance",
]

bfsi_vectors = embedding_model.encode(
    bfsi_topics,
    normalize_embeddings=True
)


def is_bfsi_query(query):

    query_vector = embedding_model.encode(
        [query],
        normalize_embeddings=True
    )

    similarity = np.dot(query_vector, bfsi_vectors.T).max()

    if similarity >= 0.40:
        return True

    print("Guardrail: Non-BFSI query blocked")
    return False


# Tier 1: Dataset Search (FAISS)

def dataset_search(query, threshold=0.75):

    query_vector = embedding_model.encode(
        [query],
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(query_vector, k=1)

    similarity = scores[0][0]
    idx = indices[0][0]

    print(f"Dataset similarity score: {similarity:.3f}")

    if similarity >= threshold:
        print("Tier 1: Database match used")
        return metadata[idx]["output"]

    return None


# Decide if RAG is needed

rag_keywords = [
    "explain",
    "definition",
    "calculate",
    "calculation",
    "formula",
    "interest",
    "policy",
    "penalty",
    "rules",
]


def needs_rag(query):

    query = query.lower()

    for word in rag_keywords:
        if word in query:
            return True

    return False


# =====================================================
# MAIN ASSISTANT PIPELINE
# =====================================================

def assistant_response(query):

    query = query.strip()

    print("\nUser Query:", query)

    # Guardrail 1: Sensitive info
    if is_blocked(query):

        return {
            "answer": "I cannot provide sensitive financial or personal information.",
            "source": "Guardrail"
        }

    # Guardrail 2: Non-BFSI topic
    if not is_bfsi_query(query):

        return {
            "answer": "I can only assist with banking, loans, EMI, payments, and financial services.",
            "source": "Guardrail"
        }

    # Tier 1: Dataset
    dataset_result = dataset_search(query)

    if dataset_result:

        return {
            "answer": dataset_result,
            "source": "Database"
        }

    # Tier 2: Local SLM
    print("Tier 2: Using Local SLM")

    slm_result = generate_response(query)

    # Tier 3: RAG (only if needed)
    if needs_rag(query):

        rag_result = rag_search(query)

        if rag_result:

            print("Tier 3: Using RAG")

            return {
                "answer": rag_result,
                "source": "RAG"
            }

    return {
        "answer": slm_result,
        "source": "SLM"
    }
