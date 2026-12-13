
import numpy as np

from google import genai
from dotenv import load_dotenv
import os


# Load environment variables
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=API_KEY)

EMBEDDING_MODEL = "gemini-embedding-001"


def generate_query_embedding(query: str):

    """
    Convert the user's question into an embedding.
    """

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config={
            "task_type": "RETRIEVAL_QUERY"
        }
    )

    return response.embeddings[0].values


def cosine_similarity(query_embedding, document_embeddings):

    """
    Calculate cosine similarity between
    the query embedding and document embeddings.
    """

    query_vector = np.array(query_embedding)

    document_vectors = np.array(document_embeddings)

    dot_products = np.dot(
        document_vectors,
        query_vector
    )

    query_norm = np.linalg.norm(query_vector)

    document_norms = np.linalg.norm(
        document_vectors,
        axis=1
    )

    similarities = dot_products / (
        document_norms * query_norm
    )

    return similarities


def retrieve_relevant_chunks(
    query: str,
    chunks: list,
    embeddings: list,
    top_k: int = 10
):

    """
    Retrieve the most relevant document chunks.
    """

    if not chunks or not embeddings:
        return []

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    # Step 1: Generate query embedding
    query_embedding = generate_query_embedding(query)

    # Step 2: Calculate similarity scores
    similarity_scores = cosine_similarity(
        query_embedding,
        embeddings
    )

    # Step 3: Get indices of top matching chunks
    top_indices = np.argsort(
        similarity_scores
    )[::-1][:top_k]

    # Step 4: Return ranked chunks
    results = []

    for index in top_indices:

        results.append({
            "chunk": chunks[index],
            "score": float(similarity_scores[index]),
            "index": int(index)
        })

    return results
