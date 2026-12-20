from src import config


def get_llm():
    """Groq-hosted Llama, or None when no GROQ_API_KEY is set (offline mode)."""
    if not config.GROQ_API_KEY:
        return None
    from langchain_groq import ChatGroq

    return ChatGroq(api_key=config.GROQ_API_KEY, model=config.GROQ_MODEL, temperature=0)
