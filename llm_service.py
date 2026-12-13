
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=API_KEY)

GENERATION_MODEL = "gemini-3.5-flash-lite"


def generate_answer(
    question: str,
    retrieved_chunks: list
):

    """
    Generate an answer using retrieved document context.
    """

    if not retrieved_chunks:

        return "No relevant information was found in the document."

    # Combine retrieved chunks into context

    context = "\n\n".join(
        [
            f"Chunk {i + 1}:\n{item['chunk']}"
            for i, item in enumerate(retrieved_chunks)
        ]
    )

    prompt = f"""
You are a document analysis assistant.

Use the provided document context to answer questions.

Rules:
1. For questions about historical facts, use only the
   information provided in the document.
2. For questions asking for predictions, estimates, or
   future values, you may infer from historical data.
3. Clearly distinguish actual historical values from
   predicted values.
4. Never present a prediction as a confirmed fact.
5. Explain the method and assumptions used for estimates.
6. If there is insufficient historical data, explain why.

For numerical predictions:
- Identify the historical values.
- Examine the trend over time.
- Estimate the requested future value.
- Explain the limitations of the estimate.

Document Context:
{context}

User Question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    return response.text
