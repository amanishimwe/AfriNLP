from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Dict, Optional

try:
    from transformers import pipeline
except ImportError:  # pragma: no cover - transformers optional
        pipeline = None  # type: ignore

LOGGER = logging.getLogger(__name__)
class TranslationProvider:
    """Base interface for translation providers."""

    name: str

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError

@dataclass
class IdentityTranslator(TranslationProvider):
    name: str = "identity"

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        return text

class HuggingFaceTranslator(TranslationProvider):
    """Thin wrapper over a Hugging Face translation pipeline."""

    def __init__(self, model_name: str):
        if pipeline is None:
            raise RuntimeError(
                "transformers is not installed. Install it with `pip install transformers sentencepiece`."
            )
        self.name = f"huggingface:{model_name}"
        self._pipeline = pipeline("translation", model=model_name)

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        result = self._pipeline(text, max_length=512)[0]
        return result["translation_text"]


class MultiHuggingFaceTranslator(TranslationProvider):
    """Collection of dedicated translation models keyed by target language."""

    def __init__(self, model_map: Dict[str, str]):
        if pipeline is None:
            raise RuntimeError(
                "transformers is not installed. Install it with `pip install transformers sentencepiece`."
            )
        if not model_map:
            raise ValueError("model_map must provide at least one language → model mapping.")
        self.name = "huggingface:multi"
        self._pipelines: Dict[str, Callable] = {}
        for lang, model_name in model_map.items():
            self._pipelines[lang] = pipeline("translation", model=model_name)

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        lang = target_lang.lower()
        if lang not in self._pipelines:
            raise KeyError(f"No translation model configured for language '{target_lang}'.")
        result = self._pipelines[lang](text, max_length=512)[0]
        return result["translation_text"]


class TranslatorRegistry:
    """Registry that maps translator identifiers to factory functions."""

    def __init__(self):
        self._registry: Dict[str, Callable[[], TranslationProvider]] = {}
        self.register("identity", IdentityTranslator)

    def register(self, key: str, factory: Callable[[], TranslationProvider]) -> None:
        self._registry[key] = factory

    def resolve(
        self,
        key: str,
        *,
        model_name: Optional[str] = None,
        lang_map: Optional[Dict[str, str]] = None,
    ) -> TranslationProvider:
        if key.startswith("hf:"):
            model = model_name or key.split("hf:", maxsplit=1)[1]
            LOGGER.info("Using Hugging Face translator: %s", model)
            return HuggingFaceTranslator(model)
        if key == "hf_multi":
            if not lang_map:
                raise ValueError("translator_models mapping is required when using 'hf_multi'.")
            LOGGER.info("Using multi-model translator with languages: %s", sorted(lang_map))
            return MultiHuggingFaceTranslator(lang_map)
        if key not in self._registry:
            raise KeyError(f"Translator '{key}' is not registered. Known: {list(self._registry.keys())}")
        return self._registry[key]()


TRANSLATOR_REGISTRY = TranslatorRegistry()

