"""Independent official-SDK stdio client; no StudyPilot client/registry imports."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ('materials', 'knowledge', 'notes')


def parameters(domain, database):
    return StdioServerParameters(command=sys.executable,
        args=['-B', '-m', 'studypilot.mcp.' + domain, '--db', str(database)], cwd=str(ROOT),
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT), os.environ.get('PYTHONPATH')]))))


async def call(domain, database, tool, arguments, metadata):
    async with stdio_client(parameters(domain, database)) as (read, write):
        async with ClientSession(read, write) as session:
            initialized = await session.initialize()
            catalog = await session.list_tools()
            if tool not in {item.name for item in catalog.tools}:
                raise ValueError('Requested tool is not exported by this Server')
            result = await session.call_tool(tool, arguments, meta=metadata)
            return {'server': initialized.server_info.name,
                    'tools': [item.model_dump(mode='json', by_alias=True) for item in catalog.tools],
                    'result': result.model_dump(mode='json', by_alias=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--server', choices=DOMAINS, default='materials')
    parser.add_argument('--tool', default='ping')
    parser.add_argument('--arguments', default='{}')
    parser.add_argument('--meta', default='{}', help='Trusted host metadata, never model-supplied consent')
    parser.add_argument('--config', action='store_true', help='Print launch configuration without starting Servers')
    args = parser.parse_args()
    try:
        arguments, metadata = json.loads(args.arguments), json.loads(args.meta)
        if not isinstance(arguments, dict) or not isinstance(metadata, dict):
            raise ValueError('arguments and meta must be JSON objects')
        database = args.db.resolve()
        if args.config:
            config = {}
            for domain in DOMAINS:
                spec = parameters(domain, database)
                config[domain] = dict(command=spec.command, args=spec.args, cwd=spec.cwd,
                                      env={'PYTHONPATH': str(ROOT)})
            output = {'mcpServers': config}
        else:
            output = asyncio.run(call(args.server, database, args.tool, arguments, metadata))
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print('MCP client failed; no automatic retry or replay: ' + type(exc).__name__, file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
