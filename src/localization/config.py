from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import yaml

@dataclass
class LocalizationConfig:
    """Configuration block controlling the localisation pipeline."""

    dataset_path: Path
    output_dir: Path
    target_languages: List[str]
    source_language: str
    translator: str
    translator_models: Dict[str, str]
    batch_size: int
    sleep_between_calls: float
    max_records: Optional[int]
    seed: int

    @classmethod
    def from_mapping(cls, data: dict, base_dir: Optional[Path] = None) -> "LocalizationConfig":
        """Build the config from a raw mapping, resolving relative paths."""

        def _resolve(path_value: str) -> Path:
            raw_path = Path(path_value)
            if raw_path.is_absolute() or base_dir is None:
                return raw_path.expanduser().resolve()
            return (base_dir / raw_path).expanduser().resolve()

        dataset_path = _resolve(data["dataset_path"])
        output_dir = _resolve(data["output_dir"])
        target_languages = _normalize_langs(data.get("target_languages", ()))

        return cls(
            dataset_path=dataset_path,
            output_dir=output_dir,
            target_languages=target_languages,
            source_language=data.get("source_language", "en"),
            translator=data.get("translator", "identity"),
            translator_models=_normalize_model_map(data.get("translator_models", {})),
            batch_size=int(data.get("batch_size", 8)),
            sleep_between_calls=float(data.get("sleep_between_calls", 0.0)),
            max_records=data.get("max_records"),
            seed=int(data.get("seed", 42)),
        )

    @classmethod
    def from_yaml(cls, path: Path) -> "LocalizationConfig":
        """Load a YAML config file."""

        with Path(path).expanduser().open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        base_dir = Path(path).parent
        return cls.from_mapping(raw, base_dir=base_dir)

    def ensure_output_dir(self) -> None:
        """Create the output directory if needed."""

        self.output_dir.mkdir(parents=True, exist_ok=True)


def _normalize_langs(languages: Sequence[str]) -> List[str]:
    if not languages:
        raise ValueError("target_languages must contain at least one language code.")
    return [lang.strip().lower() for lang in languages if lang and lang.strip()]


def _normalize_model_map(raw_map: Dict[str, str]) -> Dict[str, str]:
    return {lang.strip().lower(): model for lang, model in raw_map.items() if lang and model}

