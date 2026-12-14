from gemini_client import client

# --------------------------------
# EMBEDDING MODEL
# --------------------------------

EMBEDDING_MODEL = "gemini-embedding-001"


# --------------------------------
# GENERATE EMBEDDINGS
# --------------------------------

def generate_embeddings(chunks):

    if not chunks:
        return []

    embeddings = []

    # Process chunks in batches
    batch_size = 100

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        response = client.models.embed_content(

            model=EMBEDDING_MODEL,

            contents=batch,

            config={
                "task_type": "RETRIEVAL_DOCUMENT"
            }

        )

        # Extract vector values
        for embedding in response.embeddings:

            embeddings.append(
                embedding.values
            )

    return embeddings
