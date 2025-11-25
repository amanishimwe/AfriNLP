from __future__ import annotations
import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional
from .config import LocalizationConfig
from .translation import TRANSLATOR_REGISTRY, TranslationProvider
LOGGER = logging.getLogger(__name__)


@dataclass
class GSM8KRecord:
    """Single GSM8K style record."""

    problem_id: str
    question: str
    answer: str

    @classmethod
    def from_json(cls, data: Dict) -> "GSM8KRecord":
        question = data.get("question") or data.get("problem")
        answer = data.get("answer")
        if question is None or answer is None:
            raise ValueError("Every row must contain both 'question' and 'answer' fields.")
        problem_id = str(data.get("id") or data.get("problem_id") or data.get("index"))
        if problem_id.lower() == "none":
            problem_id = f"gsm8k-{abs(hash(question)) % 10**9}"
        return cls(problem_id=problem_id, question=question.strip(), answer=answer.strip())


@dataclass
class LocalizedEntry:
    problem_id: str
    source_language: str
    target_language: str
    question: str
    answer: str
    translator: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class LocalizationPipeline:
    """End-to-end localisation pipeline for GSM8K data."""

    def __init__(self, config: LocalizationConfig, translator: TranslationProvider):
        self.config = config
        self.translator = translator

    def load_records(self) -> Iterator[GSM8KRecord]:
        path = self.config.dataset_path
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                yield GSM8KRecord.from_json(json.loads(line))

    def localize(self, record: GSM8KRecord) -> Dict[str, LocalizedEntry]:
        localized: Dict[str, LocalizedEntry] = {}
        for lang in self.config.target_languages:
            question = self.translator.translate(record.question, self.config.source_language, lang)
            answer = self.translator.translate(record.answer, self.config.source_language, lang)
            localized[lang] = LocalizedEntry(
                problem_id=record.problem_id,
                source_language=self.config.source_language,
                target_language=lang,
                question=question,
                answer=answer,
                translator=self.translator.name,
            )
        return localized

    def run(self) -> Dict[str, Path]:
        self.config.ensure_output_dir()
        output_files = {
            lang: self.config.output_dir / f"{Path(self.config.dataset_path).stem}_{lang}.jsonl"
            for lang in self.config.target_languages
        }
        processed = 0
        start = time.time()

        for batch in _chunk(self.load_records(), self.config.batch_size):
            for record in batch:
                localized = self.localize(record)
                for lang, entry in localized.items():
                    with output_files[lang].open("a", encoding="utf-8") as f:
                        f.write(entry.to_json() + "\n")

            processed += len(batch)
            LOGGER.info("Processed %s examples", processed)
            if self.config.max_records and processed >= self.config.max_records:
                break
            if self.config.sleep_between_calls:
                time.sleep(self.config.sleep_between_calls)

        elapsed = time.time() - start
        LOGGER.info("Localised %s records in %.2fs", processed, elapsed)
        return output_files


def _chunk(iterator: Iterable[GSM8KRecord], size: int) -> Iterator[List[GSM8KRecord]]:
    batch: List[GSM8KRecord] = []
    for item in iterator:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AfriNLP localisation pipeline.")
    parser.add_argument("--config", type=Path, required=True, help="Path to localisation config YAML.")
    parser.add_argument("--translator-model", type=str, default=None, help="Model name when using hf:* translators.")
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args(args=args)


def main(cli_args: Optional[List[str]] = None) -> Dict[str, Path]:
    args = parse_args(cli_args)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="[%(levelname)s] %(message)s",
    )
    config = LocalizationConfig.from_yaml(args.config)
    translator = TRANSLATOR_REGISTRY.resolve(
        config.translator,
        model_name=args.translator_model,
        lang_map=config.translator_models,
    )
    pipeline = LocalizationPipeline(config, translator)
    return pipeline.run()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover - CLI guard
        LOGGER.exception("Pipeline failed: %s", exc)
        sys.exit(1)

