import pandas as pd
import pytest

from src.preprocessing.sample_generator import SampleGenerator


def test_sample_generator_rejects_empty_dataset():
    with pytest.raises(ValueError, match="empty"):
        SampleGenerator.create_sample(pd.DataFrame())


def test_sample_generator_caps_size_to_available_rows(tmp_path, monkeypatch):
    import src.preprocessing.sample_generator as module

    root = tmp_path
    monkeypatch.setattr(
        module.Path,
        "resolve",
        lambda self: root / "src" / "preprocessing" / "sample_generator.py",
    )
    frame = pd.DataFrame({"value": [1, 2, 3]})
    sample = SampleGenerator.create_sample(frame, sample_size=100)
    assert len(sample) == 3
