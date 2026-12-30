"""Unit tests for the in-process (serverless) renderer."""

import pytest
from datasets import Dataset as HFDataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from speculators.data_generation import local_render, preprocessing
from speculators.data_generation.local_render import (
    LOCAL_RENDER_ENDPOINT,
    configure_local_render,
    render_conversation,
)
from speculators.data_generation.render_client import RenderRouteError
from speculators.data_generation.vllm_client import InvalidResponseError

# Word-level vocabulary: every template fragment must be a whole word, since
# the Whitespace pre-tokenizer splits only on whitespace.
VOCAB = {
    "<unk>": 0,
    "USER": 1,
    "ASSISTANT": 2,
    "hello": 3,
    "hi": 4,
    "TOOL": 5,
    "tool": 6,
    "TOOLRESULT": 7,
    "command": 8,
    "pwd": 9,
}

# Like GLM's template, the assistant branch reads tool_calls arguments as a
# dict (``.items()``) and interleaved reasoning via ``reasoning_content``.
TEMPLATE = (
    "{%- if tools %} TOOL {% endif -%}"
    "{%- for m in messages %}"
    "{%- if m.role == 'user' %} USER {{ m.content }}"
    "{%- elif m.role == 'assistant' %} ASSISTANT {{ m.content }}"
    "{% if m.reasoning_content %} {{ m.reasoning_content }}{% endif %}"
    "{% if m.tool_calls %}"
    "{% for tc in m.tool_calls %}"
    "{% for k, v in tc.function.arguments.items() %} {{ k }}{% endfor %}"
    "{% endfor %}"
    "{% endif %}"
    "{%- elif m.role == 'tool' %} TOOLRESULT {{ m.content }}"
    "{%- else %} {{ 1 // 0 }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{% if add_generation_prompt %} ASSISTANT{% endif %}"
)

CONV = [
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "hi"},
]


@pytest.fixture
def model_path(tmp_path):
    """A saved tokenizer with a chat template, loadable via from_pretrained."""
    tok = Tokenizer(models.WordLevel(vocab=VOCAB, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        chat_template=TEMPLATE,
        unk_token="<unk>",
    )
    hf_tok.save_pretrained(str(tmp_path / "model"))
    configure_local_render(str(tmp_path / "model"))
    yield str(tmp_path / "model")
    local_render._config = None
    local_render._renderer = None


def test_render_matches_expected_token_ids(model_path):
    # " USER hello ASSISTANT hi ASSISTANT" / " USER hello ASSISTANT hi"
    assert render_conversation(CONV, add_generation_prompt=True) == [
        VOCAB["USER"],
        VOCAB["hello"],
        VOCAB["ASSISTANT"],
        VOCAB["hi"],
        VOCAB["ASSISTANT"],
    ]
    assert render_conversation(CONV, add_generation_prompt=False) == [
        VOCAB["USER"],
        VOCAB["hello"],
        VOCAB["ASSISTANT"],
        VOCAB["hi"],
    ]


def test_generation_prompt_render_is_prefix_of_full(model_path):
    """The boundary-derivation invariant: the conv[:j] generation-prompt render
    is a strict prefix of the conv[:j+1] full render."""
    prompt_ids = render_conversation(CONV[:1], add_generation_prompt=True)
    full_ids = render_conversation(CONV, add_generation_prompt=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids


def test_tools_are_passed_to_the_template(model_path):
    ids = render_conversation(
        CONV,
        add_generation_prompt=True,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object"},
                },
            }
        ],
    )
    assert ids[0] == VOCAB["TOOL"]


def test_truncation_keeps_prefix_on_right_and_tail_on_left(model_path):
    ids = [VOCAB["USER"], VOCAB["hello"], VOCAB["ASSISTANT"], VOCAB["hi"]]
    assert (
        render_conversation(CONV, add_generation_prompt=False, truncate_prompt_tokens=2)
        == ids[:2]
    )
    assert (
        render_conversation(
            CONV,
            add_generation_prompt=False,
            truncate_prompt_tokens=2,
            truncation_side="left",
        )
        == ids[-2:]
    )
    # No truncation when the render fits.
    assert (
        render_conversation(
            CONV, add_generation_prompt=False, truncate_prompt_tokens=100
        )
        == ids
    )


TOOL_CALL_MESSAGE = {
    "role": "assistant",
    "content": "hi",
    "tool_calls": [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "shell", "arguments": '{"command": "pwd"}'},
        }
    ],
}


def test_tool_call_string_arguments_are_parsed_like_vllm(model_path):
    """OpenAI wire format sends tool_calls arguments as a JSON string; the
    server parses them to a dict before the template (GLM's calls
    ``arguments.items()``), and so must the local render."""
    conv = [{"role": "user", "content": "hello"}, TOOL_CALL_MESSAGE]
    assert render_conversation(conv, add_generation_prompt=False) == [
        VOCAB["USER"],
        VOCAB["hello"],
        VOCAB["ASSISTANT"],
        VOCAB["hi"],
        VOCAB["command"],
    ]
    # The caller's messages are never mutated.
    assert (
        TOOL_CALL_MESSAGE["tool_calls"][0]["function"]["arguments"]
        == '{"command": "pwd"}'
    )


def test_tool_call_argument_edge_cases_coerce_to_empty_object(model_path):
    base = {
        "role": "assistant",
        "content": "hi",
        "tool_calls": [{"function": {"name": "shell", "arguments": None}}],
    }
    for arguments in ("", "not json", "[]", '"str"', "[1, 2]"):
        base["tool_calls"][0]["function"]["arguments"] = arguments
        assert render_conversation([base], add_generation_prompt=False) == [
            VOCAB["ASSISTANT"],
            VOCAB["hi"],
        ]


def test_normalize_messages_matches_vllm_postprocessing():
    messages = [
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "assistant", "content": "", "reasoning": "thinking"},
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "text", "text": "hi"},
            ],
        },
        {"role": "tool", "tool_call_id": "call_2", "content": None},
    ]
    normalized = local_render._normalize_messages(messages)
    # Empty tool_calls dropped; reasoning aliased; tool text parts joined.
    assert "tool_calls" not in normalized[0]
    assert normalized[1]["reasoning_content"] == "thinking"
    assert normalized[2]["content"] == "hello\nhi"
    assert messages[0]["tool_calls"] == []  # input untouched
    # Structured tool content and other shapes pass through untouched.
    structured = [{"role": "tool", "content": [{"type": "tool_reference", "id": "x"}]}]
    assert (
        local_render._normalize_messages(structured)[0]["content"]
        == structured[0]["content"]
    )


def test_tool_role_text_part_content_is_joined(model_path):
    ids = render_conversation(
        [
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [{"type": "text", "text": "hello"}],
            }
        ],
        add_generation_prompt=False,
    )
    assert ids == [VOCAB["TOOLRESULT"], VOCAB["hello"]]


def test_non_tool_text_parts_are_joined_for_every_role():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "first"},
                {"type": "text", "text": "second"},
            ],
        },
    ]
    normalized = local_render._normalize_messages(messages)
    assert normalized[0]["content"] == "hello"
    assert normalized[1]["content"] == "first\nsecond"
    assert messages[0]["content"] == [{"type": "text", "text": "hello"}]


def test_non_tool_render_uses_joined_text_part_content(model_path):
    ids = render_conversation(
        [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        add_generation_prompt=False,
    )
    assert ids == [VOCAB["USER"], VOCAB["hello"]]


def test_developer_turn_becomes_system_when_template_lacks_developer():
    messages = [
        {"role": "developer", "content": "rules"},
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "hi"},
    ]
    normalized = local_render._normalize_messages(messages, "{{ m.content }}")
    assert normalized == [{"role": "system", "content": "rules\n\npolicy"}, messages[2]]
    assert messages[0]["role"] == "developer"


def test_developer_turn_preserved_when_template_supports_developer():
    messages = [{"role": "developer", "content": "rules"}]
    normalized = local_render._normalize_messages(
        messages, "{{ 'developer' in m.role }}"
    )
    assert normalized[0]["role"] == "developer"


def test_normalize_tool_call_rejects_non_function_type():
    with pytest.raises(InvalidResponseError, match="type 'function'"):
        local_render._normalize_tool_call({"type": "code", "function": {}})


def test_multimodal_content_is_rejected(model_path):
    with pytest.raises(InvalidResponseError, match="multimodal"):
        render_conversation(
            [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}],
            add_generation_prompt=True,
        )


def test_template_rejection_becomes_invalid_response(model_path):
    # The template divides by zero on any non-user/assistant role.
    with pytest.raises(InvalidResponseError, match="Chat template rejected"):
        render_conversation(
            [{"role": "system", "content": "hi"}], add_generation_prompt=True
        )


def test_unconfigured_render_raises_route_error():
    local_render._config = None
    local_render._renderer = None
    with pytest.raises(RenderRouteError, match="never configured"):
        render_conversation(CONV, add_generation_prompt=True)


def test_tokenizer_without_chat_template_raises_route_error(tmp_path):
    tok = Tokenizer(models.WordLevel(vocab=VOCAB, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>").save_pretrained(
        str(tmp_path / "bare")
    )
    configure_local_render(str(tmp_path / "bare"))
    with pytest.raises(RenderRouteError, match="no chat template"):
        render_conversation(CONV, add_generation_prompt=True)


def test_encode_render_dispatches_to_local_backend(model_path):
    expected = render_conversation(CONV, add_generation_prompt=True)
    got = preprocessing._encode_render(
        CONV, LOCAL_RENDER_ENDPOINT, add_generation_prompt=True, max_length=100
    )
    assert got == expected
    # The training window is applied as right-side truncation.
    got = preprocessing._encode_render(
        CONV, LOCAL_RENDER_ENDPOINT, add_generation_prompt=True, max_length=2
    )
    assert got == expected[:2]


def test_build_training_dataset_with_local_render(model_path):
    conv = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    dataset = HFDataset.from_list([{"conversations": conv}])
    result = preprocessing.build_speculator_training_dataset(
        dataset,
        processor=PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(
                models.WordLevel(vocab=VOCAB, unk_token="<unk>")
            ),
            unk_token="<unk>",
        ),
        max_length=64,
        num_proc=1,
        render_endpoint=LOCAL_RENDER_ENDPOINT,
    )

    # One row per assistant turn, each masked from its render boundary on:
    # row 0 context is [USER hello ASSISTANT], row 1 adds [hi USER hello
    # ASSISTANT].
    assert len(result) == 2
    assert result["input_ids"][0].tolist() == [
        VOCAB["USER"],
        VOCAB["hello"],
        VOCAB["ASSISTANT"],
        VOCAB["hi"],
    ]
    assert result["loss_mask"][0].tolist() == [False, False, False, True]
    assert result["input_ids"][1].tolist() == [
        VOCAB["USER"],
        VOCAB["hello"],
        VOCAB["ASSISTANT"],
        VOCAB["hi"],
        VOCAB["USER"],
        VOCAB["hello"],
        VOCAB["ASSISTANT"],
        VOCAB["hi"],
    ]
    assert result["loss_mask"][1].tolist() == [False] * 7 + [True]


def test_get_local_render_config_tracks_parent_configuration(model_path, monkeypatch):
    assert local_render.get_local_render_config() == (model_path, False)
    monkeypatch.setattr(local_render, "_config", None)
    assert local_render.get_local_render_config() is None


def test_preprocess_batch_reconfigures_fresh_spawn_worker(model_path, monkeypatch):
    # Simulate a spawn worker whose module state is not inherited from the
    # parent; the picklable model path passed to _preprocess_batch must restore
    # the local renderer inside the worker.
    monkeypatch.setattr(local_render, "_config", None)
    monkeypatch.setattr(local_render, "_renderer", None)
    batch = {"conversations": [CONV]}
    result = preprocessing._preprocess_batch(
        batch,
        is_multimodal=False,
        render_endpoint=LOCAL_RENDER_ENDPOINT,
        max_length=64,
        local_render_model_path=model_path,
    )
    assert result["input_ids"][0].tolist() == render_conversation(
        CONV, add_generation_prompt=False
    )
    assert result["loss_mask"][0].tolist() == [False, False, False, True]


def test_openai_content_format_template_preserves_text_parts(tmp_path):
    # Templates that iterate over message.content expect OpenAI-style content
    # part dicts (vLLM "openai" format). Joining parts into a string would make
    # the loop iterate characters and silently drop the text.
    tok = Tokenizer(models.WordLevel(vocab=VOCAB, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    template = (
        "{% for m in messages %}"
        "{{ m.role }} "
        "{% for part in m.content %}"
        "{% if part['type'] == 'text' %}{{ part['text'] }} {% endif %}"
        "{% endfor %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}ASSISTANT{% endif %}"
    )
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok, chat_template=template, unk_token="<unk>"
    )
    model_dir = tmp_path / "openai-content-model"
    hf_tok.save_pretrained(str(model_dir))
    configure_local_render(str(model_dir))
    try:
        conv = [
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
        ]
        ids = render_conversation(conv, add_generation_prompt=False)
        assert VOCAB["hello"] in ids
        assert VOCAB["hi"] in ids

        # Direct normalization keeps the list for openai-format templates.
        from speculators.data_generation.local_render import _normalize_messages

        normalized = _normalize_messages(conv, template)
        assert normalized[0]["content"] == [{"type": "text", "text": "hello"}]
        assert normalized[1]["content"] == [{"type": "text", "text": "hi"}]
    finally:
        local_render._config = None
        local_render._renderer = None
