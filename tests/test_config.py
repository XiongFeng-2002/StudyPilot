"""配置读取——能力命名、缺任一字段报错并指向 .env、不泄漏服务商名。"""

import pytest

from studypilot.config import (
    ASR_RESPONSE_FORMAT,
    ContextConfig,
    LlmConfig,
    load_asr_config,
    load_context_config,
    load_kb_config,
    load_llm_config,
    load_parser_config,
    mask_key,
)
from studypilot.errors import ParamError


def _llm_env(**overrides):
    env = {
        "LLM_BASE_URL": "https://test.local/v1",
        "LLM_API_KEY": "k",
        "LLM_TEXT_MODEL": "text-m",
        "LLM_VLM_MODEL": "vlm-m",
    }
    env.update(overrides)
    return env


def _kb_env(**overrides):
    env = {
        "KB_BASE_URL": "https://test.local/v1",
        "KB_API_KEY": "k",
        "KB_EMBEDDING_MODEL": "emb-m",
        "KB_RERANK_MODEL": "rerank-m",
    }
    env.update(overrides)
    return env


def _asr_env(**overrides):
    env = {
        "ASR_BASE_URL": "https://test.local/v1",
        "ASR_API_KEY": "k",
        "ASR_MODEL": "asr-m",
    }
    env.update(overrides)
    return env


def test_missing_field_describes_what_and_points_to_dotenv():
    with pytest.raises(ParamError) as exc:
        load_llm_config({})
    assert "base_url" in str(exc.value)
    assert "LLM_BASE_URL" in str(exc.value)
    assert ".env" in str(exc.value)


def test_blank_value_counts_as_missing():
    with pytest.raises(ParamError) as exc:
        load_asr_config(_asr_env(ASR_API_KEY="   "))
    assert "api key" in str(exc.value)
    assert "ASR_API_KEY" in str(exc.value)


def test_illegal_base_url_rejected():
    with pytest.raises(ParamError) as exc:
        load_asr_config(_asr_env(ASR_BASE_URL="not-a-url"))
    assert "ASR_BASE_URL" in str(exc.value)


def test_all_fields_read_from_env():
    cfg = load_llm_config(_llm_env())
    assert cfg.base_url == "https://test.local/v1"
    assert cfg.text_model == "text-m"
    assert cfg.vlm_model == "vlm-m"
    assert cfg.enable_thinking is False
    assert LlmConfig("https://test.local", "stub", "text", "vlm").enable_thinking is False


@pytest.mark.parametrize("value,expected", [(None, None), ("", None), ("  ", None),
                                         ("true", True), ("false", False), (" FALSE ", False)])
@pytest.mark.parametrize("field", ["summary_enable_thinking", "enable_thinking"])
def test_optional_thinking_config(value, expected, field):
    key = "LLM_" + field.upper()
    assert getattr(load_llm_config(_llm_env(**{key: value})), field) is expected
    assert getattr(load_llm_config(_llm_env()), field) is (False if field == "enable_thinking" else None)


@pytest.mark.parametrize("value", ["1", "0", "yes", "null", "{}", "secret-sentinel"])
@pytest.mark.parametrize("field", ["summary_enable_thinking", "enable_thinking"])
def test_thinking_rejects_invalid_config_without_echoing_it(value, field):
    key = "LLM_" + field.upper()
    with pytest.raises(ParamError, match=key) as error:
        load_llm_config(_llm_env(**{key: value}))
    assert value not in str(error.value)


@pytest.mark.parametrize("value", [0, 1, "false", {}, []])
@pytest.mark.parametrize("field", ["summary_enable_thinking", "enable_thinking"])
def test_thinking_constructor_is_boolean_only(value, field):
    with pytest.raises(ParamError, match="LLM_" + field.upper()):
        LlmConfig("https://test.local", "stub", "text", "vlm", **{field: value})


def test_kb_fields_read_from_env():
    cfg = load_kb_config(_kb_env())
    assert cfg.base_url == "https://test.local/v1"
    assert cfg.embedding_model == "emb-m"
    assert cfg.rerank_model == "rerank-m"


def test_kb_missing_field_points_to_dotenv():
    with pytest.raises(ParamError) as exc:
        load_kb_config({})
    assert "base_url" in str(exc.value)
    assert "KB_BASE_URL" in str(exc.value)


def test_response_format_is_code_constant_not_env():
    cfg = load_asr_config(_asr_env())
    assert cfg.response_format == ASR_RESPONSE_FORMAT == "verbose_json"


def test_parser_group_loads_separately():
    cfg = load_parser_config({"PARSER_BASE_URL": "https://test.local/v1", "PARSER_API_KEY": "k"})
    assert cfg.api_key == "k"
    with pytest.raises(ParamError):
        load_llm_config({"PARSER_API_KEY": "k"})


def test_error_message_has_no_provider_name():
    with pytest.raises(ParamError) as exc:
        load_llm_config({})
    for provider in ("魔搭", "硅基流动", "MinerU", "modelscope", "siliconflow"):
        assert provider.lower() not in str(exc.value).lower()


def test_mask_key_hides_middle():
    masked = mask_key("sk-abcdefghijklmnop")
    assert "abcdefghijkl" not in masked
    assert masked.startswith("sk-")
    assert mask_key("short") == "***"


def test_context_config_defaults_and_overrides():
    assert load_context_config({}) == ContextConfig(6, 2000)
    assert load_context_config({"AGENT_HISTORY_TURNS": "2", "AGENT_RESULT_MAX_CHARS": "80"}) == ContextConfig(2, 80)
    assert load_context_config({"AGENT_HISTORY_TURNS": "0", "AGENT_RESULT_MAX_CHARS": "0"}) == ContextConfig(0, 0)


@pytest.mark.parametrize("key", ["AGENT_HISTORY_TURNS", "AGENT_RESULT_MAX_CHARS"])
@pytest.mark.parametrize("value", ["-1", "", "1.5", "abc", None, True])
def test_context_config_rejects_invalid_values(key, value):
    with pytest.raises(ParamError, match=key):
        load_context_config({key: value})


@pytest.mark.parametrize("field", ["history_turns", "result_max_chars"])
@pytest.mark.parametrize("value", [-1, True, 1.5, "2"])
def test_context_config_constructor_validates_limits(field, value):
    with pytest.raises(ParamError):
        ContextConfig(**{field: value})
