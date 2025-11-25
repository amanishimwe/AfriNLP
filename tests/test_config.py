from pathlib import Path
import pytest
from localization.config import LocalizationConfig


def test_config_from_mapping_resolves_paths(tmp_path):
    dataset = tmp_path / "data" / "gsm8k.jsonl"
    dataset.parent.mkdir(parents=True)
    dataset.write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "localized"

    mapping = {
        "dataset_path": "data/gsm8k.jsonl",
        "output_dir": "localized",
        "target_languages": ["SW", " yo "],
        "translator": "identity",
        "translator_models": {"SW": "model-sw", " rw ": "model-rw"},
    }

    cfg = LocalizationConfig.from_mapping(mapping, base_dir=tmp_path)

    assert cfg.dataset_path == dataset.resolve()
    assert cfg.output_dir == output_dir.resolve()
    assert cfg.target_languages == ["sw", "yo"]
    assert cfg.translator_models == {"sw": "model-sw", "rw": "model-rw"}


def test_config_requires_languages():
    with pytest.raises(ValueError):
        LocalizationConfig.from_mapping(
            {"dataset_path": "/tmp/a.jsonl", "output_dir": "/tmp/out", "target_languages": []}
        )

