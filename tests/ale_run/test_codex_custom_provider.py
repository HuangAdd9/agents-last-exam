from __future__ import annotations

import asyncio
import os
import tomllib
from types import SimpleNamespace

import pytest

from ale_run.agents.codex.config import CodexConfig
from ale_run.agents.codex.deployer import CodexDeployer

PROVIDER = {
    "name": "openai",
    "base_url": "https://example.test/backend-api/codex",
    "wire_api": "responses",
    "env_key": "CODEX_LB_API_KEY",
    "requires_openai_auth": False,
    "supports_websockets": True,
}


@pytest.mark.parametrize("is_linux", [True, False])
@pytest.mark.parametrize("key", [None, 'test-key-with-"quote-and-\\slash'])
def test_custom_provider_preserves_routing_auth_and_windows_mcp(tmp_path, monkeypatch, is_linux, key):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.test")
    monkeypatch.delenv("CODEX_LB_API_KEY", raising=False)
    config = CodexConfig(
        provider="custom", model="gpt-6.2-sol", reasoning_effort="max",
        model_provider_name="codex-lb", model_provider_config=dict(PROVIDER), api_key=key,
    )
    executor = SimpleNamespace(
        config=config, work_dir=str(tmp_path / "work"),
        sandbox=SimpleNamespace(
            is_linux=is_linux,
            node="/usr/bin/node" if is_linux else r"C:\Program Files\nodejs\node.exe",
            mcp_server_dir="/opt/cua" if is_linux else r"C:\Tools\cua",
        ),
        env={} if key else {"CODEX_LB_API_KEY": "test-env-key"},
        cua_bridge_url=lambda: "http://127.0.0.1:5000",
    )
    deployer = CodexDeployer(executor)
    asyncio.run(deployer._write_codex_config(config))
    rendered = tomllib.loads((tmp_path / ".codex/config.toml").read_text())
    assert rendered["model_provider"] == "codex-lb"
    assert rendered["model_reasoning_effort"] == "max"
    assert "openrouter" not in rendered["model_providers"]
    expected = dict(PROVIDER)
    if key:
        expected.pop("env_key")
        expected["experimental_bearer_token"] = key
    assert rendered["model_providers"]["codex-lb"] == expected
    assert "\\" not in rendered["mcp_servers"]["cua"]["command"]
    child_env = deployer._build_env(config)
    assert "OPENAI_API_KEY" not in child_env
    assert "OPENAI_BASE_URL" not in child_env
    if not key:
        assert child_env["CODEX_LB_API_KEY"] == "test-env-key"
    assert config.model_provider_config == PROVIDER


def test_custom_provider_requires_its_own_credential(monkeypatch):
    monkeypatch.delenv("CODEX_LB_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    config = CodexConfig(provider="custom", model_provider_config=dict(PROVIDER))
    deployer = CodexDeployer(SimpleNamespace(config=config, env={}))
    with pytest.raises(RuntimeError, match="requires api_key"):
        deployer._build_env(config)


def test_custom_provider_can_use_openai_named_env_without_removing_it(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-custom-key")
    config = CodexConfig(
        provider="custom", model_provider_config=PROVIDER | {"env_key": "OPENAI_API_KEY"},
    )
    env = CodexDeployer(SimpleNamespace(config=config, env={}))._build_env(config)
    assert env["OPENAI_API_KEY"] == os.environ["OPENAI_API_KEY"]


@pytest.mark.parametrize("overrides", [
    {"model_provider_name": ""},
    {"model_provider_name": "bad.name"},
    {"model_provider_config": {}},
    {"model_provider_config": PROVIDER | {"wire_api": "chat"}},
    {"model_provider_config": PROVIDER | {"experimental_bearer_token": "not-allowed"}},
    {"model_provider_config": PROVIDER | {"bad.key": "value"}},
])
def test_custom_provider_rejects_invalid_settings(overrides):
    arguments = {"provider": "custom", "model_provider_config": dict(PROVIDER)} | overrides
    with pytest.raises(ValueError):
        CodexConfig(**arguments)
