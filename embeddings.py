
import os

from dotenv import load_dotenv
from google import genai


# --------------------------------
# LOAD ENVIRONMENT VARIABLES
# --------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file."
    )


# --------------------------------
# INITIALIZE GEMINI CLIENT
# --------------------------------

client = genai.Client(
    api_key=API_KEY
)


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
