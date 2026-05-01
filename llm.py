import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def get_llm() -> ChatOpenAI:
    """
    Return the configured LLM instance.
    Swap model/provider here without touching app.py.
    """
    model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Set it in your environment or .env.")

    return ChatOpenAI(
        model=model,
        temperature=0.4,
        api_key=api_key,
        base_url=GROQ_BASE_URL,
    )