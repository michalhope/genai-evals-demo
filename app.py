import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


llm_client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1"
)

# -------------------------
# GenAI app
# -------------------------

def main(inputs: dict) -> dict:

    response = llm_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": inputs["question"]
            }
        ],
        temperature=0
    )

    return {
        "output": response.choices[0].message.content
    }
