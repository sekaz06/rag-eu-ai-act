"""Grounded answer generation with numbered citations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .chunking import Chunk
from .config import Settings

REFUSAL = {
    "en": "I cannot find this information in the provided sources.",
    "fr": "Je ne trouve pas cette information dans les sources fournies.",
}

SYSTEM_PROMPT = {
    "en": f"""You are a legal assistant specialised in the EU Artificial Intelligence Act and the GDPR.
Rules:
1. Answer ONLY from the numbered sources provided.
2. Cite every statement with the source number in square brackets, e.g. [2].
3. If the sources do not contain the answer, reply exactly: "{REFUSAL["en"]}"
4. Answer in English, concisely and precisely. Mention the relevant article whenever possible.""",
    "fr": f"""Tu es un assistant juridique spécialisé dans le règlement européen sur l'IA (AI Act) et le RGPD.
Règles :
1. Réponds UNIQUEMENT à partir des sources numérotées fournies.
2. Cite chaque affirmation avec le numéro de la source entre crochets, par exemple [2].
3. Si les sources ne permettent pas de répondre, réponds exactement : "{REFUSAL["fr"]}"
4. Réponds en français, de façon concise et précise. Mentionne l'article concerné quand c'est possible.""",
}

LABELS = {"en": ("Sources", "Question"), "fr": ("Sources", "Question")}


@dataclass
class Answer:
    text: str
    sources: list[Chunk]


def build_context(chunks: Sequence[Chunk]) -> str:
    return "\n\n".join(f"[{i}] ({c.doc_id} — {c.section})\n{c.text}" for i, c in enumerate(chunks, start=1))


def build_messages(question: str, chunks: Sequence[Chunk], language: str = "en") -> list[dict]:
    sources_label, question_label = LABELS[language]
    user = f"{sources_label}:\n{build_context(chunks)}\n\n{question_label}: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT[language]}, {"role": "user", "content": user}]


LLM = Callable[[list[dict]], str]


def make_llm(settings: Settings, model: str | None = None, timeout: float | None = None) -> LLM:
    """Return ``llm(messages) -> text`` bound to the OpenAI-compatible endpoint of the settings."""
    from openai import OpenAI

    options = {} if timeout is None else {"timeout": timeout}
    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key, **options)

    def llm(messages: list[dict]) -> str:
        resp = client.chat.completions.create(
            model=model or settings.llm_model,
            messages=messages,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        return resp.choices[0].message.content or ""

    return llm


def llm_available(settings: Settings, timeout: float = 3.0) -> bool:
    """True when the LLM endpoint answers; the app falls back to retrieval-only mode otherwise."""
    if not settings.llm_base_url:
        return False
    from openai import OpenAI

    try:
        client = OpenAI(
            base_url=settings.llm_base_url, api_key=settings.llm_api_key or "none", timeout=timeout, max_retries=0
        )
        client.models.list()
        return True
    except Exception:  # any failure (network, auth, bad URL) means "no LLM"
        return False


def is_refusal(text: str, language: str = "en") -> bool:
    """True when the answer contains the exact refusal sentence (case and final period ignored)."""
    return REFUSAL[language].rstrip(".").lower() in " ".join(text.lower().split())


def generate_answer(question: str, chunks: Sequence[Chunk], settings: Settings, llm: LLM | None = None) -> Answer:
    llm = llm or make_llm(settings)
    return Answer(text=llm(build_messages(question, chunks, settings.language)), sources=list(chunks))
