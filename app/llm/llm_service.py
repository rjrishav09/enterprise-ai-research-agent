"""
LLM abstraction layer.

Why this exists: business logic (the agent) should never call a specific
provider's SDK directly. It calls `LLMService.generate(...)`. Swapping
Anthropic for another provider, adding a fallback model (Q53), or routing
simple tasks to a smaller/cheaper model (Q49) all become changes localized
to this file only.
"""
from abc import ABC, abstractmethod
from tenacity import retry, stop_after_attempt, wait_exponential
from app.config import get_settings


SYSTEM_PROMPT = """You are an Enterprise Research Assistant.
Answer the user's question using ONLY the provided context excerpts.
Rules:
- If the context does not contain enough information to answer confidently, say so explicitly instead of guessing.
- Do not invent facts, numbers, or sources that are not present in the context.
- Keep the answer concise and business-appropriate.
- Do not reveal internal chain-of-thought; give a direct answer plus a short justification referencing which excerpts you used.
"""


class BaseLLMProvider(ABC):
    @abstractmethod
    def generate(self, system: str, user: str) -> str:
        ...


class AnthropicProvider(BaseLLMProvider):
    def __init__(self):
        import anthropic
        settings = get_settings()
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY not configured")
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.anthropic_model
        self.max_tokens = settings.max_tokens

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def generate(self, system: str, user: str) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in resp.content if block.type == "text")


class GroqProvider(BaseLLMProvider):
    """
    Groq runs open models (Llama, etc.) on custom inference hardware — very
    fast, OpenAI-style chat API, generous free tier. Good fit for a
    build-challenge demo where speed and cost matter more than picking one
    specific frontier model; the abstraction here means swapping back to
    Anthropic later is a one-line config change, not a code change.
    """
    def __init__(self):
        from groq import Groq
        settings = get_settings()
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY not configured")
        self.client = Groq(api_key=settings.groq_api_key)
        self.model = settings.groq_model
        self.max_tokens = settings.max_tokens

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def generate(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content


class MockProvider(BaseLLMProvider):
    """
    Deterministic offline provider used for local demos / tests / CI when no
    external LLM API key is configured. Lets the whole pipeline (ingestion ->
    retrieval -> "reasoning" -> validation) run and be demoed end-to-end
    without any network dependency, then swaps to AnthropicProvider in one
    config change for the live technical validation.
    """
    def generate(self, system: str, user: str) -> str:
        # Extract the context block the agent embedded in the user prompt
        marker = "CONTEXT:"
        if marker in user:
            context = user.split(marker, 1)[1].split("QUESTION:")[0].strip()
            question = user.split("QUESTION:", 1)[-1].strip()
            if not context:
                return "I don't have enough information in the enterprise knowledge base to answer this confidently."
            snippet = context[:400].replace("\n", " ")
            return (
                f"Based on the retrieved enterprise sources, here is a summary relevant to: '{question}'. "
                f"{snippet}..."
            )
        return "No context available."


def get_llm_provider() -> BaseLLMProvider:
    settings = get_settings()
    if settings.llm_provider == "groq":
        return GroqProvider()
    if settings.llm_provider == "anthropic":
        return AnthropicProvider()
    return MockProvider()


class LLMService:
    def __init__(self):
        self.provider = get_llm_provider()

    def generate(self, user_prompt: str, system_prompt: str = SYSTEM_PROMPT) -> str:
        return self.provider.generate(system_prompt, user_prompt)
