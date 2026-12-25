"""Transport-only subprocess fixture: PID, malformed replies and deliberate disconnects."""
import argparse
import json
import os
from pathlib import Path

from mcp.server.mcpserver import Context
from pydantic import StrictStr

from studypilot.mcp.base import build_server
from studypilot.tools.contract import ToolResult

parser = argparse.ArgumentParser()
parser.add_argument('--db', required=True)
parser.add_argument('--mode', choices=('normal', 'early-exit'), default='normal')
args = parser.parse_args()


def event(kind, **data):
    with (Path(args.db).parent / 'transport-events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(kind=kind, pid=os.getpid(), **data)) + '\n')


event('started')
if args.mode == 'early-exit':
    os._exit(23)
server = build_server('transport-fixture', instructions='Local deterministic transport checks only')


@server.tool()
async def echo(ctx: Context, value: StrictStr = '') -> dict:
    event('echo', value=value)
    metadata = (ctx.request_context.meta or {}).get('studypilot', {})
    return ToolResult.ok(dict(pid=os.getpid(), value=value, task_id=metadata.get('task_id'))).to_dict()


@server.tool()
async def disconnect() -> dict:
    event('disconnect')
    os._exit(23)


@server.tool()
async def malformed() -> str:
    event('malformed')
    return 'not JSON and not a ToolResult'


try:
    server.run(transport='stdio')
finally:
    event('stopped')
