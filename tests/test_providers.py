"""Custom provider discovery and Codex argument generation. No model calls."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import workflow_runner as runtime


class ProviderDiscoveryTests(unittest.TestCase):
    def setUp(self):
        # Isolate from any ambient provider configuration.
        self.env = {
            key: os.environ.get(key)
            for key in ("TCS_PROVER_CUSTOM_BASE_URL", "TCS_PROVER_CUSTOM_API_KEY",
                        "TCS_PROVER_CUSTOM_MODEL", "TCS_PROVER_PROVIDERS_FILE",
                        "DEEPSEEK_API_KEY")
        }
        for key in self.env:
            os.environ.pop(key, None)
        self.settings_patcher = patch.object(
            runtime, "CLAUDE_SETTINGS_PATH", Path(tempfile.mkdtemp()) / "settings.json"
        )
        self.settings_patcher.start()
        self.addCleanup(self.settings_patcher.stop)
        self.addCleanup(self._restore)

    def _restore(self):
        for key, value in self.env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_no_configuration_yields_only_builtin_models(self):
        self.assertEqual(
            runtime.available_models(),
            ("gpt-6-astra", "gpt-5.6-sol", "gpt-5.6-terra",
             "gpt-5.6-luna", "deepseek-v4-pro"),
        )
        self.assertEqual(runtime.custom_providers(), [])

    def test_env_provider_is_registered_as_custom(self):
        os.environ["TCS_PROVER_CUSTOM_BASE_URL"] = "https://api.example.com/v1"
        os.environ["TCS_PROVER_CUSTOM_API_KEY"] = "sk-test"
        os.environ["TCS_PROVER_CUSTOM_MODEL"] = "my-model"
        provider = next(p for p in runtime.custom_providers() if p["id"] == "custom")
        self.assertEqual(provider["model"], "my-model")
        self.assertEqual(provider["base_url"], "https://api.example.com/v1")
        self.assertIn("custom", runtime.available_models())

    def test_claude_gateway_auto_registered_from_settings(self):
        self.settings_patcher.stop()
        folder = tempfile.mkdtemp()
        settings = Path(folder) / "settings.json"
        settings.write_text(json.dumps({
            "env": {
                "ANTHROPIC_BASE_URL": "https://gateway.example.com",
                "ANTHROPIC_AUTH_TOKEN": "sk-gateway-token",
                "ANTHROPIC_DEFAULT_OPUS_MODEL": "hsn8086.com/deepseek-v4-pro",
                "ANTHROPIC_DEFAULT_SONNET_MODEL": "other-model",
            },
        }), encoding="utf-8")
        patch.object(runtime, "CLAUDE_SETTINGS_PATH", settings).start()
        self.addCleanup(patch.stopall)
        provider = next(
            p for p in runtime.custom_providers() if p["id"] == "claude-gateway"
        )
        self.assertEqual(provider["model"], "hsn8086.com/deepseek-v4-pro")
        self.assertEqual(provider["base_url"], "https://gateway.example.com/v1")
        self.assertEqual(provider["wire_api"], "responses")
        self.assertEqual(provider["key"], "sk-gateway-token")
        self.assertIn("claude-gateway", runtime.available_models())

    def test_claude_gateway_absent_without_credentials(self):
        self.settings_patcher.stop()
        patch.object(
            runtime, "CLAUDE_SETTINGS_PATH",
            Path(tempfile.mkdtemp()) / "missing.json",
        ).start()
        self.addCleanup(patch.stopall)
        self.assertNotIn("claude-gateway", runtime.available_models())


class ProviderArgumentsTests(unittest.TestCase):
    def test_deepseek_arguments_use_responses_wire_and_catalog(self):
        args = runtime.provider_arguments("deepseek-v4-pro")
        joined = " ".join(args)
        self.assertIn('model_provider="deepseek"', joined)
        self.assertIn('model_providers.deepseek.base_url="https://api.deepseek.com"', joined)
        self.assertIn('model_providers.deepseek.wire_api="responses"', joined)
        self.assertIn("model_catalog_json=", joined)

    def test_custom_provider_uses_responses_wire_and_generated_catalog(self):
        os.environ["TCS_PROVER_CUSTOM_BASE_URL"] = "https://api.example.com/v1"
        os.environ["TCS_PROVER_CUSTOM_API_KEY"] = "sk-test"
        os.environ["TCS_PROVER_CUSTOM_MODEL"] = "my-model"
        args = runtime.provider_arguments("custom")
        joined = " ".join(args)
        self.assertIn('model_providers.custom.wire_api="responses"', joined)
        self.assertIn('model_providers.custom.env_key="TCS_PROVER_CUSTOM_TOKEN"', joined)
        self.assertIn("model_catalog_json=", joined)
        # Credential never appears in process arguments.
        self.assertNotIn("sk-test", joined)

    def test_openai_model_has_no_provider_arguments(self):
        self.assertEqual(runtime.provider_arguments("gpt-6-astra"), [])

    def test_provider_key_reads_inline_key_first(self):
        provider = {"key": "inline-token", "key_env": "MISSING_ENV"}
        self.assertEqual(runtime.provider_key(provider), "inline-token")


if __name__ == "__main__":
    unittest.main()
