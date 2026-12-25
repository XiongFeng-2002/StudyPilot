"""Contract placeholders only; no downloads, generation, image reads or tool exposure."""
import ast
from copy import deepcopy
import inspect
import json
from pathlib import Path

import pytest

from studypilot.agent.registry import default_registry
from studypilot.tools import placeholders
from studypilot.tools.contract import TOOL_GROUPS, ToolResult

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    (placeholders.fetch_link, 'https://video.example.invalid/watch/1'),
    (placeholders.fetch_article, 'https://article.example.invalid/paper'),
    (placeholders.make_quiz, [{'material_id': 1, 'notes': [{'text': 'stored note'}]}]),
    (placeholders.cross_material_review, [{'material_id': 1}, {'material_id': 2}]),
    (placeholders.show_video_frames, {'segment_id': 1, 'start_ms': 0, 'end_ms': 1000,
        'frames': ['not-a-real-frame.png'], 'description': 'stored description'}),
)


@pytest.mark.parametrize('handler,arguments', CASES)
def test_placeholder_returns_not_implemented_without_file_output_or_input_mutation(handler, arguments, tmp_path, monkeypatch):
    original = deepcopy(arguments)
    monkeypatch.chdir(tmp_path)
    result = handler(arguments)
    assert not result.is_ok and not result.is_waiting
    assert '未实现' in result.reason
    assert result.data == {'state': 'not_implemented', 'feature': handler.__name__}
    assert ToolResult.from_dict(json.loads(json.dumps(result.to_dict()))) == result
    assert handler(arguments) == result
    assert arguments == original and not list(tmp_path.iterdir())


@pytest.mark.parametrize('handler,arguments', CASES)
def test_placeholder_documents_all_four_future_contract_sections(handler, arguments):
    doc = inspect.getdoc(handler)
    assert all(section + '：' in doc for section in ('功能', '输入约束', '输出约束', '预期行为'))
    assert inspect.signature(handler).return_annotation is ToolResult


def test_placeholders_are_not_registered_or_discoverable_as_available_tools():
    registry = default_registry()
    names = {handler.__name__ for handler, _ in CASES}
    assert not names.intersection(registry.names())
    assert not any(name in registry.describe_all() for name in names)
    for name in names:
        assert not registry.invoke(name, {}).is_ok
    directory = registry.load_tools().data['groups']
    assert {group['name'] for group in directory} == set(TOOL_GROUPS)
    for _, members in TOOL_GROUPS.values():
        assert not names.intersection(members)


def test_current_product_modules_do_not_import_the_future_contracts():
    for path in (ROOT / 'studypilot').rglob('*.py'):
        if path.name == 'placeholders.py':
            continue
        for node in ast.walk(ast.parse(path.read_text('utf-8'))):
            if isinstance(node, ast.Import):
                assert all(not item.name.endswith('.placeholders') for item in node.names), path
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or '').endswith('.placeholders'), path
                assert all(item.name != 'placeholders' for item in node.names), path
