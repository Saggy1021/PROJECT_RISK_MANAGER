"""
utils/llm_provider.py
LLM provider — Groq via direct SDK (avoids langchain-groq version conflicts)
Falls back to Ollama if Groq fails.
"""
import logging
from config import LLM_PROVIDER, OLLAMA_MODEL, OLLAMA_BASE_URL, GROQ_API_KEY, GROQ_MODEL

logger = logging.getLogger(__name__)


def get_llm():
    """Return LangChain-compatible LLM for CrewAI agents."""
    if LLM_PROVIDER == "groq" and GROQ_API_KEY:
        try:
            # Use langchain_community's ChatOpenAI pointed at Groq's OpenAI-compatible endpoint
            from langchain_community.chat_models import ChatOpenAI
            logger.info(f"Using Groq via OpenAI-compatible endpoint: {GROQ_MODEL}")
            return ChatOpenAI(
                model=GROQ_MODEL,
                openai_api_key=GROQ_API_KEY,
                openai_api_base="https://api.groq.com/openai/v1",
                temperature=0.1,
                max_tokens=1000,
            )
        except Exception as e:
            logger.error(f"Groq init failed: {e} — falling back to Ollama")

    # Fallback to Ollama
    from langchain_community.llms import Ollama
    logger.info(f"Using Ollama LLM: {OLLAMA_MODEL}")
    return Ollama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.1)


def get_llm_raw(prompt: str, system: str = "") -> str:
    """Direct API call using Groq SDK or Ollama."""
    if LLM_PROVIDER == "groq" and GROQ_API_KEY:
        try:
            from groq import Groq
            client = Groq(api_key=GROQ_API_KEY)
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=0.2,
                max_tokens=1000,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Groq raw call failed: {e}")
            return f"Error calling Groq API: {e}"

    # Fallback to Ollama
    import requests
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={"model": OLLAMA_MODEL, "messages": messages, "stream": False,
                  "options": {"temperature": 0.2, "num_predict": 1000}},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "")
    except Exception as e:
        return f"Error: Make sure 'ollama serve' is running. ({e})"