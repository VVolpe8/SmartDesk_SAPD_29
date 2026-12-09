"""Adapter verso Gemini + File Search: isola l'SDK di Google dal resto del servizio.

Per cambiare provider LLM basta scrivere un altro adapter con lo stesso metodo `generate`.
"""
from dataclasses import dataclass, field

from google import genai
from google.genai import types


@dataclass
class LLMResult:
    text: str
    sources: list[str] = field(default_factory=list)


class GeminiAdapter:
    def __init__(self, api_key: str, model: str, timeout_s: float):
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),  # millisecondi
        )
        self._model = model

    def generate(self, prompt: str, store_name: str) -> LLMResult:
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                tools=[types.Tool(file_search=types.FileSearch(file_search_store_names=[store_name]))],
            ),
        )
        return LLMResult(text=(response.text or "").strip(), sources=self._sources(response))

    @staticmethod
    def _sources(response) -> list[str]:
        """Titoli dei documenti usati dal retrieval (grounding metadata)."""
        titles = []
        try:
            chunks = response.candidates[0].grounding_metadata.grounding_chunks or []
            for ch in chunks:
                ctx = getattr(ch, "retrieved_context", None)
                title = getattr(ctx, "title", None) if ctx else None
                if title and title not in titles:
                    titles.append(title)
        except (AttributeError, IndexError, TypeError):
            pass
        return titles


class MockAdapter:
    """Sostituisce Gemini nei test, senza consumare quota (GEMINI_MOCK=true)."""

    def generate(self, prompt: str, store_name: str) -> LLMResult:
        return LLMResult(
            text=f"[MOCK] Risposta di prova generata per lo store {store_name}.\n"
                 "Fonte: Documento di esempio, art. 1",
            sources=["Documento di esempio"],
        )
