"""No model service or GPU required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .codex_mapping_smoke import HARMONY_TOOLS, audit_execution, mcp_overrides


class PermissionsTest(unittest.TestCase):
    def test_scientific_environment_is_explicitly_forwarded(self):
        values = {
            "HARMONY_DEPLOYMENT_CONFIG": "/tmp/deployment.json",
            "HARMONY_VIB2MOL_CKPT": "/tmp/best.pth",
            "HARMONY_VIB2MOL_FINAL_CKPT": "/tmp/final.pth",
            "HARMONY_WORKER_NAMESPACE": "vps-test",
            "OPENAI_API_KEY": "not-to-be-forwarded",
        }
        with patch.dict("os.environ", values, clear=True):
            config = mcp_overrides()
        for name in values:
            key = f"mcp_servers.harmony.env.{name}"
            if name == "OPENAI_API_KEY":
                self.assertNotIn(key, config)
            else:
                self.assertEqual(config[key], values[name])

    def test_only_named_tools_are_preapproved(self):
        config = mcp_overrides()
        self.assertEqual(config['mcp_servers.harmony.default_tools_approval_mode'], 'prompt')
        self.assertEqual(config['mcp_servers.harmony.enabled_tools'], list(HARMONY_TOOLS))
        self.assertTrue(config['mcp_servers.harmony.required'])
        for name in HARMONY_TOOLS:
            self.assertEqual(config[f'mcp_servers.harmony.tools.{name}.approval_mode'], 'approve')
        self.assertFalse(any('sandbox' in key for key in config))

    def test_failed_approval_not_success(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'events.jsonl'
            path.write_text(json.dumps({'type': 'item.completed', 'item': {
                'type': 'mcp_tool_call', 'server': 'harmony', 'status': 'failed',
                'error': {'message': 'MCP tool call requires approval, but approval policy is never'}}}))
            result = audit_execution(path)
            self.assertEqual(result['harmony_transport_completed'], 0)
            self.assertEqual(len(result['approval_errors']), 1)


if __name__ == '__main__':
    unittest.main()
