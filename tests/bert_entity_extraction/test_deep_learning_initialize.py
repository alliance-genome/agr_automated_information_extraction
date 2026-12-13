"""SCRUM-7136: deep_learning.initialize() builds the transformers pipeline with transformers'
warnings off, so its "Device set to use cpu" warning never reaches stderr (the log stream labels
stderr ERROR and the alerter fires on it), and leaves transformers' verbosity as it found it so
later warnings still show."""
import logging
from types import SimpleNamespace

import pytest
from transformers.utils import logging as transformers_logging

from bert_entity_extraction.gene_finding import deep_learning

# the logger transformers' pipeline() warns through (transformers/pipelines/base.py)
PIPELINE_LOGGER = "transformers.pipelines.base"


def device_warning_would_show():
    return transformers_logging.get_logger(PIPELINE_LOGGER).isEnabledFor(logging.WARNING)


@pytest.fixture
def warned_during_pipeline(monkeypatch):
    """initialize() with the tokenizer and model stubbed; the list records, for each pipeline()
    call, whether transformers would have emitted the device warning."""
    monkeypatch.setattr(deep_learning, "model_pipeline", None)
    # replaced whole: without torch, even reading AutoModelForSequenceClassification's attributes raises
    monkeypatch.setattr(deep_learning, "AutoTokenizer",
                        SimpleNamespace(from_pretrained=lambda *args, **kwargs: "tokenizer"))
    monkeypatch.setattr(deep_learning, "AutoModelForSequenceClassification",
                        SimpleNamespace(from_pretrained=lambda *args, **kwargs: "model"))
    calls = []

    def fake_pipeline(*args, **kwargs):
        calls.append(device_warning_would_show())
        return "pipeline"

    monkeypatch.setattr(deep_learning, "pipeline", fake_pipeline)
    verbosity = transformers_logging.get_verbosity()
    transformers_logging.set_verbosity_warning()
    yield calls
    transformers_logging.set_verbosity(verbosity)


def test_pipeline_is_built_with_transformers_warnings_off(warned_during_pipeline):
    deep_learning.initialize("unused")

    assert deep_learning.model_pipeline == "pipeline"
    assert warned_during_pipeline == [False]


def test_initialize_restores_transformers_verbosity(warned_during_pipeline):
    deep_learning.initialize("unused")

    assert transformers_logging.get_verbosity() == transformers_logging.WARNING
    assert device_warning_would_show()


def test_initialize_restores_verbosity_when_pipeline_fails(warned_during_pipeline, monkeypatch):
    def failing_pipeline(*args, **kwargs):
        raise RuntimeError("no model")

    monkeypatch.setattr(deep_learning, "pipeline", failing_pipeline)
    with pytest.raises(RuntimeError):
        deep_learning.initialize("unused")

    assert transformers_logging.get_verbosity() == transformers_logging.WARNING
