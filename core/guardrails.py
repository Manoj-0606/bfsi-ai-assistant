import numpy as np
from sentence_transformers import SentenceTransformer

# Load embedding model once
model = SentenceTransformer("all-MiniLM-L6-v2")


# Sensitive banking topics to block
SENSITIVE_TOPICS = [
    "account number",
    "credit card number",
    "cvv",
    "card details",
    "password",
    "otp",
    "pin number",
    "bank account details",
    "customer personal data",
    "transaction details of other users",
]


# Out-of-domain topics
OUT_OF_DOMAIN_TOPICS = [
    "weather",
    "sports",
    "cricket",
    "movies",
    "politics",
    "news unrelated to banking",
]


# Convert topics to embeddings once
sensitive_embeddings = model.encode(SENSITIVE_TOPICS)
out_domain_embeddings = model.encode(OUT_OF_DOMAIN_TOPICS)


SAFE_RESPONSE = (
    "I cannot provide sensitive financial or personal information. "
    "Please contact your bank's official support channel."
)

OUT_OF_SCOPE_RESPONSE = (
    "I am a banking assistant and can only help with banking-related queries."
)


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def semantic_check(query, topic_embeddings, threshold=0.75):

    query_embedding = model.encode(query)

    for topic_embedding in topic_embeddings:
        similarity = cosine_similarity(query_embedding, topic_embedding)

        if similarity > threshold:
            return True

    return False


def check_guardrails(query):

    query = query.lower()

    # Sensitive info protection
    if semantic_check(query, sensitive_embeddings):
        return SAFE_RESPONSE

    # Out-of-domain protection
    if semantic_check(query, out_domain_embeddings):
        return OUT_OF_SCOPE_RESPONSE

    return None
