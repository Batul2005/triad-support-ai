from typing import Literal
from langchain_core.language_models.chat_models import BaseChatModel
from app.config import get_settings

AgentRole = Literal["supervisor", "specialist"]


def get_llm(role: AgentRole = "specialist", provider_override: str | None = None) -> BaseChatModel:
    """
    Factory returning a LangChain ChatModel for any provider.
    Default: 100% free local Ollama (temperature=0 for deterministic decisions).
    """
    s = get_settings()
    provider = (provider_override or s.llm_provider).lower()

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        model_name = s.ollama_supervisor_model if role == "supervisor" else s.ollama_specialist_model
        return ChatOllama(
            model=model_name,
            base_url=s.ollama_base_url,
            temperature=0,
            num_ctx=8192,      # Enough room for tool schemas + RAG excerpts!
            num_predict=1024,
        )

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=s.gemini_model,
            google_api_key=s.google_api_key,
            temperature=0,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=s.openai_model, api_key=s.openai_api_key, temperature=0)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=s.anthropic_model, api_key=s.anthropic_api_key, temperature=0)

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")