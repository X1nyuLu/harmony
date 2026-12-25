"""Tool-free Codex intent-to-parameter smoke. Model-service traffic is still required."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil
import tomllib

from .configuration import ROOT, load_config

HARMONY_TOOLS = (
    'inspect_spectrum', 'compare_spectra', 'get_job_status',
    'submit_prediction', 'rank_candidate_spectra',
    'submit_candidate_verification', 'propose_structures',
    'extract_spectral_peaks', 'validate_structures',
)


def agent_model(*, required=True):
    """Offline question sets may leave the model open until a run is frozen."""
    model = os.environ.get("HARMONY_AGENT_MODEL", "").strip()
    if not model and required:
        raise ValueError("Set HARMONY_AGENT_MODEL to the Codex model ID for this experiment")
    return model or None


def checked_csv(question, name, expected_hash):
    if name not in {"raman.csv", "amino_acid_references.csv"}:
        raise ValueError(f"Unexpected benchmark CSV: {name}")
    data = (question.parent / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"Benchmark CSV changed: {question.parent.name}/{name}")
    return data


def model_service_overrides():
    """Inherit only the selected model transport, never user tools or policies.

    Credentials remain in the inherited environment/auth store. Do not copy
    literal API keys or HTTP headers into argv or the saved run configuration.
    """
    home = Path(os.environ.get('CODEX_HOME', str(Path.home() / '.codex')))
    config_path = home / 'config.toml'
    if not config_path.is_file():
        return []
    config = tomllib.loads(config_path.read_text())
    provider = config.get('model_provider')
    if not provider:
        return []
    definition = config.get('model_providers', {}).get(provider, {})
    if definition.get('experimental_bearer_token') or definition.get('http_headers'):
        raise ValueError('Use environment-based provider credentials for isolated Codex runs')
    env_key = definition.get('env_key')
    if env_key and not os.environ.get(env_key):
        raise ValueError(f'Model provider {provider!r} requires environment variable {env_key}')
    overrides = ['-c', f'model_provider={json.dumps(provider)}']
    transport = {}
    for key in ('name', 'base_url', 'env_key', 'env_key_instructions', 'wire_api',
                'requires_openai_auth', 'supports_websockets',
                'request_max_retries', 'stream_max_retries', 'stream_idle_timeout_ms'):
        if key in definition:
            transport[key] = definition[key]
    if definition.get('env_http_headers'):
        transport['env_http_headers'] = definition['env_http_headers']
    if transport:
        # CLI override paths split on dots without TOML key unquoting. Put
        # provider/header names inside a TOML value, not in the override path.
        def inline_toml(value):
            if isinstance(value, dict):
                return '{' + ', '.join(
                    f'{json.dumps(key)} = {inline_toml(item)}'
                    for key, item in value.items()) + '}'
            return json.dumps(value)

        overrides += ['-c', 'model_providers=' + inline_toml({provider: transport})]
    return overrides


def mcp_overrides():
    """Preauthorize only the explicitly requested local scientific tools."""
    overrides = {
        'mcp_servers.harmony.command': sys.executable,
        'mcp_servers.harmony.args': ['-m', 'harmony_mcp.server'],
        'mcp_servers.harmony.cwd': str(ROOT),
        'mcp_servers.harmony.env.HARMONY_TOOL_SETTING': 'both',
        'mcp_servers.harmony.startup_timeout_sec': 60,
        'mcp_servers.harmony.tool_timeout_sec': 120,
        'mcp_servers.harmony.required': True,
        'mcp_servers.harmony.enabled_tools': list(HARMONY_TOOLS),
        'mcp_servers.harmony.default_tools_approval_mode': 'prompt',
    }
    # Codex filters stdio environments: forward host-selected scientific settings
    # explicitly, never credentials or arbitrary inherited variables.
    for name in (
        'HARMONY_SEARCH_GUIDANCE_VERSION', 'HARMONY_WORKER_NAMESPACE',
        'HARMONY_DEPLOYMENT_CONFIG', 'HARMONY_MODEL_DIR', 'HARMONY_VIB2MOL_REPO',
        'HARMONY_VIB2MOL_PYTHON', 'HARMONY_VIB2MOL_CKPT',
        'HARMONY_VIB2MOL_FINAL_CKPT', 'HARMONY_HARMONET_CKPT',
        'HARMONY_METADATA_DIR', 'CUDA_VISIBLE_DEVICES',
    ):
        value = os.environ.get(name)
        if value is not None:
            overrides[f'mcp_servers.harmony.env.{name}'] = value
    for tool in HARMONY_TOOLS:
        overrides[f'mcp_servers.harmony.tools.{tool}.approval_mode'] = 'approve'
    return overrides


def audit_execution(path):
    """Execution diagnostics, not a scientific correctness score."""
    calls, failures = [], []
    for line in path.read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = event.get('item', {})
        if event.get('type') != 'item.completed':
            continue
        if item.get('type') == 'mcp_tool_call' and item.get('server') in ('harmony', 'vib2mol'):
            calls.append(item)
        if item.get('type') == 'file_change' and item.get('status') == 'failed':
            failures.append(item)
    return {'tool_names': [c.get('tool') for c in calls], 'harmony_calls': len(calls),
            'harmony_transport_completed': sum(c.get('status') == 'completed' for c in calls),
            'approval_errors': [c['error'] for c in calls if 'requires approval' in str(c.get('error'))],
            'failed_file_changes': len(failures),
            'note': 'Transport completion is not scientific task success; inspect tool result and artifacts.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", type=Path, required=True)
    parser.add_argument("--csv-attachment", nargs=2, action="append", default=[],
                        metavar=("FILENAME", "SHA256"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--direct-question", action="store_true", help="Send original question verbatim; no parameter-mapping instructions")
    parser.add_argument("--local-tools", action="store_true", help="Allow sandboxed local code/file tools, but no web, MCP, apps or network access")
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh"), default="low")
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--mcp", action="store_true", help="Expose only the local HARMONY MCP server")
    parser.add_argument('--mcp-only', action='store_true', help='No local shell; use host-prepared inputs via MCP')
    parser.add_argument('--peptide-fold', type=int, choices=range(5))
    parser.add_argument('--peptide-harmony-bank', nargs=2, metavar=('PATH', 'SHA256'))
    parser.add_argument('--peptide-review', choices=('control', 'harmony'))
    parser.add_argument('--cpu-only', action='store_true', help='Force all scientific MCP inference onto CPU')
    args = parser.parse_args()
    if args.mcp_only:
        args.mcp = True
        args.local_tools = False
    if args.mcp and not args.direct_question:
        parser.error('--mcp requires --direct-question')
    if args.peptide_fold is not None and not args.mcp_only:
        parser.error('Peptide fold requires --mcp-only')
    if args.peptide_harmony_bank and args.peptide_fold is None:
        parser.error('HARMONY peptide predictions require --peptide-fold')
    if args.peptide_review and (args.peptide_fold is None or
                                bool(args.peptide_harmony_bank) != (args.peptide_review == 'harmony')):
        parser.error('A peptide review needs a fold and only the HARMONY arm accepts a prediction bank')
    if args.cpu_only and not args.mcp:
        parser.error('--cpu-only requires MCP')
    model = agent_model()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.direct_question:
        prompt = args.question.read_text()
    else:
        config = load_config()
        vocabulary = json.loads((Path(config["metadata_dir"]) / "metadata_vocab.json").read_text())
        fields = ("sample_phase", "preparation", "matrix_high", "matrix_low")
        contract = {key: list(vocabulary[key]) for key in fields}
        prompt = (
            "这是一个独立的自然语言到科学工具参数的接口测试，不需要实际预测光谱。"
            "你没有工具，也不得搜索网络或读取文件。只根据下面的用户请求与通用接口说明输出一个 JSON 对象，勿用 Markdown。\n"
            "接口：submit_prediction(smiles, metadata)。metadata 可按 ir/raman 分别提供实验条件；"
            "只为用户请求的模态填条件。允许字段 sample_phase, preparation, matrix_high, matrix_low, matrix_boundary_cm1。"
            "未明确给出的字段省略或填 unknown；boundary 可为 null。不要补充未提供的相态。"
            "同一介质覆盖整谱时，matrix_high 与 matrix_low 相同。\n"
            f"合法类别值：{json.dumps(contract, ensure_ascii=False)}\n"
            "输出格式：{\"tool\":\"submit_prediction\",\"arguments\":{\"smiles\":\"...\",\"metadata\":{...}},"
            "\"requested_modalities\":[...],\"explanation\":\"简要说明条件映射\"}。\n\n"
            "用户请求：\n" + args.question.read_text()
        )
    (args.output / "prompt.txt").write_text(prompt)
    # Outside the repository: no benchmark answer files or repo instructions in cwd.
    with tempfile.TemporaryDirectory(prefix="harmony-codex-mapping-") as workspace:
        # Only this question's observed files, never sibling questions or evaluator answers.
        if args.direct_question:
            for name, expected_hash in args.csv_attachment:
                (Path(workspace) / name).write_bytes(checked_csv(args.question, name, expected_hash))
            for modality in ("ir", "raman"):
                source = args.question.parent / f"{modality}.txt"
                if source.is_file():
                    shutil.copyfile(source, Path(workspace) / source.name)
        command = ["codex", "--no-daemon", "exec", "--ignore-user-config", "--ignore-rules",
                   "--ephemeral", "--skip-git-repo-check", "--sandbox", "workspace-write" if args.local_tools else "read-only",
                   "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
                   "-c", 'sandbox_workspace_write.network_access=false',
                   "-c", f'model_reasoning_effort="{args.effort}"', "-m", model,
                   "--json", "-C", workspace, "-o", str(args.output / "response.txt")]
        command += model_service_overrides()
        if args.local_tools:
            command += ['--add-dir', workspace]
            # Pin local execution features rather than inheriting version defaults.
            for feature in ('shell_tool', 'unified_exec', 'code_mode_host'):
                command += ['--enable', feature]
        if args.mcp:
            # Explicit server only; do not inherit unrelated user-configured tools.
            overrides = mcp_overrides()
            overrides['mcp_servers.harmony.env.HARMONY_INPUT_DIR'] = workspace
            if args.cpu_only:
                overrides['mcp_servers.harmony.env.HARMONY_CPU_ONLY'] = '1'
                overrides['mcp_servers.harmony.env.CUDA_VISIBLE_DEVICES'] = ''
                overrides['mcp_servers.harmony.env.OMP_NUM_THREADS'] = '4'
                overrides['mcp_servers.harmony.env.MKL_NUM_THREADS'] = '4'
            else:
                overrides['mcp_servers.harmony.env.HARMONY_GPU_ONLY'] = '1'
            if args.mcp_only:
                overrides['developer_instructions'] = (
                    'This run permits only the local harmony MCP tools. Do not execute shell commands '
                    'or edit files. Input filenames in the question are available directly to MCP '
                    'tools as relative paths. Scientific tools save results; report their artifact paths. '
                    'Do not search the web, reference answers, other tasks, or previous run results. '
                    'Scientific jobs may take time; poll get_job_status until finished.')
            if args.peptide_fold is not None:
                if args.peptide_review:
                    from scripts.peptide.peptide_review_server import ARM_TOOLS
                    TOOLS = ARM_TOOLS[args.peptide_review]
                    server = 'mcp_servers.harmony.'
                    module = 'scripts.peptide.peptide_review_server'
                elif args.peptide_harmony_bank:
                    from scripts.peptide.harmony_agent_server import TOOLS
                    server = 'mcp_servers.harmony.'
                    module = 'scripts.peptide.harmony_agent_server'
                else:
                    from scripts.peptide.agent_models import TOOLS
                    server = 'mcp_servers.vib2mol.'
                    module = 'scripts.peptide.agent_server'
                overrides = {
                    server+'command': sys.executable,
                    server+'args': ['-m', module], server+'cwd': str(ROOT),
                    server+'env.PEPTIDE_AGENT_DEVICE': 'cpu' if args.cpu_only else 'cuda:0',
                    server+'env.PEPTIDE_AGENT_FOLD': str(args.peptide_fold),
                    server+'env.HARMONY_INPUT_DIR': workspace, server+'required': True,
                    server+'startup_timeout_sec': 90, server+'tool_timeout_sec': 540,
                    server+'enabled_tools': list(TOOLS),
                    'developer_instructions': 'Use the provided observations and tools at your discretion. '
                        'You may propose any sequence. Only use the current sample, no external data.',
                }
                if args.peptide_review:
                    overrides[server+'args'].append(args.peptide_review)
                if args.peptide_harmony_bank:
                    path, digest = args.peptide_harmony_bank
                    overrides[server+'env.PEPTIDE_HARMONY_BANK'] = path
                    overrides[server+'env.PEPTIDE_HARMONY_BANK_SHA256'] = digest
                for variable in ('CUDA_VISIBLE_DEVICES', 'HARMONY_VIB2MOL_PYTHON'):
                    if variable in os.environ:
                        overrides[server+'env.'+variable] = os.environ[variable]
                for name in TOOLS:
                    overrides[server+f'tools.{name}.approval_mode'] = 'approve'
            for key, value in overrides.items():
                command += ['-c', f'{key}={json.dumps(value)}']
        disabled = ["apps", "plugins", "hooks", "multi_agent",
                        "browser_use", "browser_use_external", "computer_use", "image_generation",
                        "skill_search", "remote_plugin"]
        if not args.local_tools:
            disabled += ["shell_tool", "unified_exec", "code_mode"]
            if args.mcp_only:
                # Needed for MCP discovery/dispatch; this is not a shell executor.
                command += ['--enable', 'code_mode_host']
            else:
                disabled.append('code_mode_host')
        for feature in disabled:
            command += ["--disable", feature]
        command += ["--enable", "skip_host_skill_discovery", "-"]
        (args.output / "run_config.json").write_text(json.dumps({"command": command,
            "scope": (f"Paired peptide review ({args.peptide_review})" if args.peptide_review else "Autonomous peptide sequencing with optional HARMONY forward predictions" if args.peptide_harmony_bank else "Autonomous peptide sequencing with optional Vib2Mol tools" if args.peptide_fold is not None else "Original question; HARMONY MCP only, no local shell" if args.mcp_only else "Original question; local HARMONY MCP plus sandboxed local tools" if args.mcp else "Original question; sandboxed local tools only, no MCP" if args.local_tools else "Original question; text-only knowledge baseline; no tools or MCP"
                      if args.direct_question else "Intent mapping only; no MCP execution or scientific prediction"),
            "network_policy": "Web search/apps/plugins/browser disabled; shell network disabled; model-service connection required",
            "mcp_enabled": args.mcp, 'mcp_only': args.mcp_only, 'cpu_only': args.cpu_only}, indent=2))
        # Check the host's filesystem separately from the agent's sandbox.
        # This is diagnostic only: it must not satisfy the agent write preflight.
        with tempfile.TemporaryFile(dir=workspace) as probe:
            probe.write(b'host write check')
            probe.flush()
        (args.output / 'host_diagnostics.json').write_text(json.dumps({
            'codex_version': subprocess.run(['codex', '--version'], capture_output=True, text=True).stdout.strip(),
            'workspace': workspace, 'host_workspace_write': True,
            'uid': os.getuid(), 'workspace_mode': oct(Path(workspace).stat().st_mode & 0o777),
        }, indent=2))
        with (args.output / "events.jsonl").open("w") as events, (args.output / "stderr.log").open("w") as errors:
            result = subprocess.run(command, input=prompt, text=True, stdout=events, stderr=errors,
                                    cwd=workspace,
                                    timeout=args.timeout or (600 if args.local_tools else 180), env={**os.environ, "TERM": "dumb"})
        if args.local_tools or args.mcp_only:
            for file in Path(workspace).rglob("*"):
                if file.is_file() and not file.is_symlink() and file.stat().st_size <= 20 * 1024**2:
                    target = args.output / "artifacts" / file.relative_to(workspace)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, target)
        if result.returncode:
            raise RuntimeError(f"Codex exited {result.returncode}; inspect {args.output / 'stderr.log'}")
        audit = audit_execution(args.output / 'events.jsonl')
        (args.output / 'execution_audit.json').write_text(json.dumps(audit, indent=2))
        if args.mcp and audit['approval_errors']:
            raise RuntimeError('MCP approval blocked: infrastructure failure, not completed scientific task')
    response = (args.output / "response.txt").read_text()
    if not args.direct_question:
        response = json.loads(response)
        (args.output / "response.json").write_text(json.dumps(response, ensure_ascii=False, indent=2))
    print(json.dumps({"output": str(args.output), "response": response}, ensure_ascii=False))


if __name__ == "__main__":
    main()
