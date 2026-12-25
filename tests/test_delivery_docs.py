"""Public documentation and packaging metadata checks (no private records required)."""
from pathlib import Path
import re
import tomllib
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DOCS = (
    'README.md',
    'docs/ARCHITECTURE.md',
    'docs/MCP挂载.md',
    'eval/README.md',
    'scripts/README.md',
)


@pytest.mark.parametrize('name', PUBLIC_DOCS)
def test_public_docs_have_resolvable_local_markdown_links(name):
    path = ROOT / name
    text = path.read_text('utf-8')
    for target in re.findall(r'\]\(([^)]+)\)', text):
        target = target.strip('<>')
        if '://' in target or target.startswith('#'):
            continue
        local = unquote(target.split('#', 1)[0])
        assert (path.parent / local).is_file(), (name, target)


def test_readme_commands_match_current_entrypoints_and_template():
    text = (ROOT / 'README.md').read_text('utf-8')
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text('utf-8'))
    assert project['project']['scripts']['studypilot'] == 'studypilot.cli:main'
    for marker in (
        '-m studypilot chroma',
        '-m streamlit run studypilot/ui/app.py',
        '-- --db var/db/studypilot.sqlite',
        '127.0.0.1:8501',
        '127.0.0.1:8000',
        'pip install -e ".[dev]"',
        'pip check',
        'Test-Path -LiteralPath .env',
    ):
        assert marker in text
    template = (ROOT / '.env.example').read_text('utf-8')
    for group in ('LLM_', 'KB_', 'ASR_', 'PARSER_'):
        assert group in text and group in template


def test_license_and_package_metadata_are_declared():
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text('utf-8'))['project']
    assert project['license'] == {'text': 'MIT'}
    assert project['readme'] == 'README.md'
    license_text = (ROOT / 'LICENSE').read_text('utf-8')
    assert license_text.startswith('MIT License\n')
    assert 'Permission is hereby granted' in license_text
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in license_text
    assert '[MIT License](LICENSE)' in (ROOT / 'README.md').read_text('utf-8')


def test_packaged_skill_and_prompt_resources_are_declared_not_assumed_from_var():
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text('utf-8'))
    data = project['tool']['setuptools']['package-data']
    assert 'prompts/*.json' in data['studypilot.agent'] and '*.md' in data['studypilot.skills']
    for name in (
        'studypilot/agent/prompts/system.json',
        'studypilot/skills/video-notes.md',
        'studypilot/skills/paper-notes.md',
    ):
        assert (ROOT / name).is_file()


def test_public_docs_link_the_mcp_and_evaluation_guides():
    text = (ROOT / 'README.md').read_text('utf-8')
    assert '](docs/MCP挂载.md)' in text
    assert '](eval/README.md)' in text
    assert '](docs/ARCHITECTURE.md)' in text
