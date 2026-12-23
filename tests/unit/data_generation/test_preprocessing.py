import logging
from typing import Any

import pytest

from speculators.data_generation import preprocessing


def test_preprocess_batch_replays_whitelisted_render_params(monkeypatch):
    calls: list[Any] = []

    def fake_render(endpoint, messages, *, add_generation_prompt, **kwargs):
        calls.append(kwargs.get("render_params"))
        return [100 + i for i in range(len(messages))]

    monkeypatch.setattr(preprocessing, "render_conversation", fake_render)
    conv = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "again"},
        {"role": "assistant", "content": "there"},
    ]
    result = preprocessing._preprocess_batch(
        {
            "conversations": [conv],
            "metadata": [
                {
                    "sampling_params": {
                        "reasoning_effort": "high",
                        "chat_template_kwargs": {"enable_thinking": True},
                        "temperature": 0.7,
                    }
                }
            ],
        },
        is_multimodal=False,
        render_endpoint="http://render.test",
        max_length=64,
    )

    expected = {
        "reasoning_effort": "high",
        "chat_template_kwargs": {"enable_thinking": True},
    }
    assert len(result["input_ids"]) == 2
    assert calls == [expected] * 4


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        "bad",
        {},
        {"id": 1},
        {"sampling_params": None},
        {"sampling_params": {"reasoning_effort": ""}},
        {"sampling_params": {"reasoning_effort": 7}},
    ],
)
def test_row_render_params_ignores_absent_or_unusable_metadata(caplog, metadata):
    preprocessing._render_params_warned.clear()
    with caplog.at_level(logging.WARNING, logger="speculators"):
        assert preprocessing._row_render_params(metadata) is None
    assert not any("sampling_params is not a dict" in r.message for r in caplog.records)


def test_row_render_params_warns_once_for_non_dict_sampling_params(caplog):
    preprocessing._render_params_warned.clear()
    with caplog.at_level(logging.WARNING, logger="speculators"):
        for _ in range(3):
            assert preprocessing._row_render_params({"sampling_params": "bad"}) is None
    warns = [r for r in caplog.records if "sampling_params is not a dict" in r.message]
    assert len(warns) == 1
