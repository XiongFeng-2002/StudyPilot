"""外部依赖检查与"缺了怎么办"的提示。"""

from studypilot import preflight


def test_missing_tools_are_reported_with_hint():
    problems = preflight.check_tools(which=lambda name: None)
    assert [p.what for p in problems] == ["ffmpeg", "ffprobe"]
    assert all(p.hint.strip() for p in problems)


def test_no_problems_when_tools_present():
    problems = preflight.check_tools(which=lambda name: f"C:/bin/{name}.exe")
    assert problems == []


def test_format_problems_is_actionable():
    text = preflight.format_problems(preflight.check_tools(which=lambda name: None))
    assert "ffmpeg" in text
    assert "怎么办" in text
    assert "PATH" in text
