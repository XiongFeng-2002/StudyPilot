"""启动行为——缺配置时明确提示并指向 .env、不泄漏服务商名，配齐后通过。"""

from studypilot import cli, preflight


def _set_all_env(monkeypatch):
    for k, v in {
        "LLM_BASE_URL": "http://test.local/v1",
        "LLM_API_KEY": "ms-key",
        "LLM_TEXT_MODEL": "t",
        "LLM_VLM_MODEL": "v",
        "KB_BASE_URL": "http://test.local/v1",
        "KB_API_KEY": "kb-key",
        "KB_EMBEDDING_MODEL": "e",
        "KB_RERANK_MODEL": "r",
        "ASR_BASE_URL": "http://test.local/v1",
        "ASR_API_KEY": "sk-key",
        "ASR_MODEL": "a",
    }.items():
        monkeypatch.setenv(k, v)


def test_missing_config_exits_with_message(monkeypatch, capsys):
    _set_all_env(monkeypatch)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)

    code = cli.main(["check"])
    out = capsys.readouterr().out

    assert code == 2
    assert "base_url" in out
    assert "LLM_BASE_URL" in out
    assert ".env" in out
    assert "配置没读通" in out


def test_config_command_masks_keys_and_hides_provider(monkeypatch, capsys):
    _set_all_env(monkeypatch)
    monkeypatch.setenv("LLM_API_KEY", "ms-abcdefghijklmnop")
    monkeypatch.setenv("KB_API_KEY", "kb-abcdefghijklmnop")
    monkeypatch.setenv("ASR_API_KEY", "sk-abcdefghijklmnop")

    code = cli.main(["config"])
    out = capsys.readouterr().out

    assert code == 0
    assert "ms-abcdefghijklmnop" not in out
    assert "kb-abcdefghijklmnop" not in out
    assert "sk-abcdefghijklmnop" not in out
    assert "abcdefghijkl" not in out
    assert "mnop" in out
    assert "魔搭" not in out
    assert "MinerU" not in out


def test_missing_ffmpeg_exits_one_with_hint(monkeypatch, capsys):
    _set_all_env(monkeypatch)
    monkeypatch.setattr(preflight.shutil, "which", lambda name: None)

    code = cli.main(["check"])
    out = capsys.readouterr().out

    assert code == 1
    assert "ffmpeg" in out and "怎么办" in out


def test_all_good_exits_zero(monkeypatch, capsys):
    _set_all_env(monkeypatch)
    monkeypatch.setattr(preflight.shutil, "which", lambda name: f"C:/bin/{name}.exe")

    code = cli.main(["check"])
    out = capsys.readouterr().out

    assert code == 0
    assert "一切就绪" in out
