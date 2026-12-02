from dataclasses import asdict
from types import SimpleNamespace

import pytest

from ale_run.agents.claude_code.config import ClaudeCodeConfig
from ale_run.agents.claude_code.deployer import ClaudeCodeDeployer
from ale_run.orchestration.factory import build_config


def test_timeouts_survive_config_transport_and_override_stale_guest_environment(monkeypatch):
    for variable in (
        "API_TIMEOUT_MS", "CLAUDE_STREAM_IDLE_TIMEOUT_MS", "CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS",
        "API_FORCE_IDLE_TIMEOUT", "CLAUDE_ENABLE_STREAM_WATCHDOG", "CLAUDE_ENABLE_BYTE_WATCHDOG",
    ):
        monkeypatch.setenv(variable, "stale-image-setting")
    config = build_config(ClaudeCodeConfig, asdict(ClaudeCodeConfig(
        provider="direct", api_key="local-only", api_timeout_s=5460,
        stream_idle_timeout_s=5460, byte_stream_idle_timeout_s=120,
        force_body_idle_timeout=False,
    )))
    deployer = ClaudeCodeDeployer(SimpleNamespace(config=config, env={}))
    env = deployer._build_env(config)
    assert env["API_TIMEOUT_MS"] == "5460000"
    assert env["CLAUDE_STREAM_IDLE_TIMEOUT_MS"] == "5460000"
    assert env["CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS"] == "120000"
    assert env["API_FORCE_IDLE_TIMEOUT"] == "0"
    assert env["CLAUDE_ENABLE_STREAM_WATCHDOG"] == "1"
    assert env["CLAUDE_ENABLE_BYTE_WATCHDOG"] == "1"


@pytest.mark.parametrize("field,value", [
    ("api_timeout_s", 0), ("api_timeout_s", True), ("api_timeout_s", float("inf")),
    ("api_timeout_s", "5400"), ("stream_idle_timeout_s", 299),
    ("stream_idle_timeout_s", float("nan")), ("byte_stream_idle_timeout_s", 9),
    ("byte_stream_idle_timeout_s", 1801), ("force_body_idle_timeout", "false"),
])
def test_invalid_or_silently_clamped_timeout_is_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        ClaudeCodeConfig(**{field: value})


def test_unconfigured_direct_harness_retains_existing_network_policy(monkeypatch):
    monkeypatch.setenv("API_TIMEOUT_MS", "91000")
    monkeypatch.setenv("API_FORCE_IDLE_TIMEOUT", "1")
    config = ClaudeCodeConfig(provider="direct", api_key="local-only")
    deployer = ClaudeCodeDeployer(SimpleNamespace(config=config, env={}))
    env = deployer._build_env(config)
    assert env["API_TIMEOUT_MS"] == "91000"
    assert env["API_FORCE_IDLE_TIMEOUT"] == "1"
