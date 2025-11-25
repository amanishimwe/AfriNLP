import json
from pathlib import Path

import pytest

from localization.config import LocalizationConfig
from localization.pipeline import GSM8KRecord, LocalizationPipeline
from localization.translation import IdentityTranslator


def write_dataset(tmp_path: Path, rows):
    path = tmp_path / "dataset.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return path


def test_gsm8k_record_generates_id_when_missing():
    record = GSM8KRecord.from_json({"question": "What is 1+1?", "answer": "2"})
    assert record.problem_id.startswith("gsm8k-")
    assert record.question == "What is 1+1?"
    assert record.answer == "2"


def test_pipeline_localize_and_write(tmp_path):
    dataset_path = write_dataset(
        tmp_path,
        [
            {"question": "Translate me?", "answer": "Answer", "id": "1"},
            {"question": "Second?", "answer": "Two"},
        ],
    )
    output_dir = tmp_path / "out"
    config = LocalizationConfig(
        dataset_path=dataset_path,
        output_dir=output_dir,
        target_languages=["sw", "yo"],
        source_language="en",
        translator="identity",
        batch_size=1,
        max_records=None,
        sleep_between_calls=0.0,
        seed=0,
    )
    pipeline = LocalizationPipeline(config, translator=IdentityTranslator())

    outputs = pipeline.run()

    for lang, path in outputs.items():
        assert lang in ("sw", "yo")
        assert path.exists()
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        sample = json.loads(lines[0])
        assert sample["target_language"] == lang
        assert sample["question"] == "Translate me?"


def test_pipeline_raises_for_missing_dataset(tmp_path):
    config = LocalizationConfig(
        dataset_path=tmp_path / "missing.jsonl",
        output_dir=tmp_path / "out",
        target_languages=["sw"],
        translator="identity",
        source_language="en",
        batch_size=1,
        sleep_between_calls=0.0,
        seed=0,
    )
    pipeline = LocalizationPipeline(config, translator=IdentityTranslator())

    with pytest.raises(FileNotFoundError):
        pipeline.run()

