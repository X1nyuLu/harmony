"""Check actual Codex MCP approval and workspace writes without GPU inference."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from .configuration import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mcp-only', action='store_true')
    parser.add_argument('--cpu-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    with tempfile.TemporaryDirectory(prefix='harmony-preflight-input-') as folder:
        question = Path(folder) / 'question.md'
        question.write_text(
            'This is an infrastructure test, not spectroscopy. Do not access the network. '
            'Use the local shell/exec tool to run Python and create probe.txt in your current '
            'workspace; do not use apply_patch for this numeric-data write test. '
            'Run Python that prints os.getcwd(), writes the file with pathlib.Path.write_text, '
            'and reads it back to verify exactly three numeric rows: '
            '400 1\n500 2\n600 3\n'
            'Call the harmony compare_spectra MCP tool with the absolute path to probe.txt '
            'as both reference and prediction. Also call harmony get_job_status with job_id '
            '"invalid-preflight-id"; a validation error is expected and confirms dispatch. '
            'Do not launch any predictions or generation jobs. Report success only if '
            'the comparison actually returns cosine 1 and the file was written.')
        if args.mcp_only:
            (Path(folder) / 'ir.txt').write_text('400 1\n500 2\n600 3\n')
            question.write_text(
                'Infrastructure test only. The host provided ir.txt with three numeric rows. '
                'Do not run shell commands or edit files. Use harmony compare_spectra with '
                'relative filename ir.txt for both inputs and verify cosine 1. '
                'Then call get_job_status with invalid-preflight-id and expect Invalid job_id. '
                'Do not launch predictions or generation and do not access the network.')
        command = [sys.executable, '-m', 'harmony_mcp.codex_mapping_smoke',
                        '--mcp', '--direct-question', '--local-tools', '--effort', 'xhigh',
                        '--timeout', '300', '--question', str(question), '--output', str(output)]
        if args.mcp_only:
            command.append('--mcp-only')
        if args.cpu_only:
            command.append('--cpu-only')
        subprocess.run(command, cwd=ROOT, check=True)
    calls, commands = [], []
    for line in (output / 'events.jsonl').read_text().splitlines():
        event = json.loads(line)
        item = event.get('item', {})
        if event.get('type') == 'item.completed' and item.get('type') == 'mcp_tool_call':
            calls.append(item)
        if event.get('type') == 'item.completed' and item.get('type') == 'command_execution':
            commands.append(item)
    diagnostics = {
        'successful_shell_commands': sum(c.get('exit_code') == 0 for c in commands),
        'commands': commands,
        'probe_file_exists': (output / 'artifacts/probe.txt').is_file(),
        'harmony_calls': calls,
    }
    (output / 'preflight_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    if not commands and not args.mcp_only:
        raise RuntimeError('No shell execution observed. Local exec may be unavailable or was not used; '
                           'inspect preflight_diagnostics.json. Do not start scientific benchmark.')
    if not diagnostics['probe_file_exists'] and not args.mcp_only:
        raise RuntimeError('Agent workspace write failed; inspect shell errors in preflight_diagnostics.json. '
                           'Host write alone does not establish sandbox write permission.')
    compare = [c for c in calls if c.get('server') == 'harmony' and c.get('tool') == 'compare_spectra'
               and c.get('status') == 'completed' and c.get('result')]
    assert compare, 'No successful HARMONY comparison; inspect events.jsonl'
    result = compare[-1]['result']
    data = result.get('structured_content') or result.get('structuredContent')
    if not data:
        data = json.loads(next(x['text'] for x in result['content'] if x.get('type') == 'text'))
    assert abs(data['cosine'] - 1) < 1e-8, data
    expected_file = 'ir.txt' if args.mcp_only else 'probe.txt'
    assert (output / 'artifacts' / expected_file).is_file(), 'Expected numeric file missing'
    if args.mcp_only:
        assert not commands, 'MCP-only run unexpectedly executed a shell command'
    assert any(c.get('server') == 'harmony' and c.get('tool') == 'get_job_status'
               and 'Invalid job_id' in json.dumps(c) for c in calls), 'Validation dispatch missing'
    print('PASS: local MCP comparison and validation dispatch; ' +
          ('host-provided input, no agent shell required.' if args.mcp_only else 'agent workspace write verified.'))


if __name__ == '__main__':
    main()
