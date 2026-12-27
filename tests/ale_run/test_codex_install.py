from __future__ import annotations

import os
import subprocess
import tomllib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ale_run.agents import _bootstrap
from ale_run.agents.codex.config import CodexConfig
from ale_run.agents.codex.deployer import CodexDeployer


@pytest.mark.asyncio
@pytest.mark.parametrize("required", [True, False])
async def test_cua_startup_is_required_only_when_requested(tmp_path, monkeypatch, required):
    monkeypatch.setenv("HOME", str(tmp_path))
    config = CodexConfig(provider="chatgpt", **({"require_cua_mcp": True} if required else {}))
    executor = SimpleNamespace(
        config=config, work_dir=str(tmp_path / "episode"),
        sandbox=SimpleNamespace(is_linux=False, node=r"C:\node.exe", mcp_server_dir=r"C:\cua"),
        cua_bridge_url=lambda: "http://localhost:5000",
    )
    deployer = CodexDeployer(executor)
    await deployer._write_codex_config(config)
    path = tmp_path / ".ale" / "codex-account" / "episode" / "config.toml"
    bridge = tomllib.loads(path.read_text(encoding="utf-8"))["mcp_servers"]["cua"]
    assert bridge["command"] == "C:/node.exe"
    if required:
        assert bridge["required"] is True
        assert bridge["startup_timeout_sec"] == 60
    else:
        assert "required" not in bridge
        assert "startup_timeout_sec" not in bridge


@pytest.mark.asyncio
async def test_empty_patch_url_installs_and_uses_pinned_npm_codex(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stock mode must not demand a fork after npm installation succeeds."""
    config = CodexConfig(
        codex_version="0.153.4",
        fork_version="",
        patched_binary_url="",
        patched_binary_url_windows="",
    )
    sandbox = SimpleNamespace(is_linux=True, mcp_server_dir="/opt/cua-mcp-server")
    executor = SimpleNamespace(
        config=config,
        sandbox=sandbox,
        work_dir=str(tmp_path / "codex-run"),
    )
    deployer = CodexDeployer(executor)
    installed = False

    async def fake_ensure_npm() -> str:
        return "/usr/bin/npm"

    async def fake_install(version: str) -> None:
        nonlocal installed
        assert version == "0.153.4"
        installed = True

    async def fake_ensure_cua(_sandbox) -> None:
        return None

    async def fake_write_config(_config) -> None:
        return None

    def fake_which(command: str) -> str | None:
        if command == "codex" and installed:
            return "/usr/local/bin/codex"
        return None

    def fake_run(*_args, **_kwargs):
        return SimpleNamespace(returncode=0, stdout="codex-cli 0.153.4\n", stderr="")

    monkeypatch.setattr(_bootstrap, "ensure_npm", fake_ensure_npm)
    monkeypatch.setattr(_bootstrap, "ensure_cua_mcp_server", fake_ensure_cua)
    monkeypatch.setattr("ale_run.agents.codex.deployer.shutil.which", fake_which)
    monkeypatch.setattr("ale_run.agents.codex.deployer.subprocess.run", fake_run)
    monkeypatch.setattr(deployer, "_npm_install_codex", fake_install)
    monkeypatch.setattr(deployer, "_write_codex_config", fake_write_config)

    await deployer.install()

    assert installed
    assert deployer._codex_path == "/usr/local/bin/codex"
    assert deployer.version == "0.153.4"


@pytest.mark.asyncio
@pytest.mark.parametrize("proxy_url", [None, "http://10.0.0.1:7890"])
async def test_npm_install_uses_configured_proxy_only_for_install(tmp_path, monkeypatch, proxy_url):
    config = CodexConfig(provider="chatgpt", proxy_url=proxy_url)
    work_dir = tmp_path / "codex run"
    deployer = CodexDeployer(SimpleNamespace(config=config, work_dir=work_dir))
    deployer._npm_path = "npm.cmd"
    deployer._is_windows = True
    monkeypatch.setenv("HTTPS_PROXY", "http://inherited:8080")
    monkeypatch.setenv("npm_config_https_proxy", "http://inherited:8080")
    monkeypatch.setenv("NO_PROXY", "localhost")
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout="", stderr=""))
    monkeypatch.setattr("ale_run.agents.codex.deployer.subprocess.run", run)

    await deployer._npm_install_codex("0.171.0")

    install, prefix = run.call_args_list
    logs_dir = work_dir / "npm-logs"
    assert logs_dir.is_dir()
    assert install.args[0] == [
        "npm.cmd", "install", "-g", "--force", f"--logs-dir={logs_dir}",
        "--logs-max=10", "--timing", "@openai/codex@0.171.0",
    ]
    assert install.kwargs["timeout"] == 900
    env = install.kwargs["env"]
    if proxy_url is None:
        assert env is None
    else:
        assert env["HTTP_PROXY"] == env["HTTPS_PROXY"] == proxy_url
        assert env["npm_config_proxy"] == env["npm_config_https_proxy"] == proxy_url
        assert env["NO_PROXY"] == "localhost"
    assert prefix.args[0] == ["npm.cmd", "prefix", "-g"]
    assert prefix.kwargs["timeout"] == 60
    assert "env" not in prefix.kwargs
    assert os.environ["HTTPS_PROXY"] == os.environ["npm_config_https_proxy"] == "http://inherited:8080"


@pytest.mark.asyncio
async def test_windows_npm_install_timeout_preserves_debug_log(tmp_path, monkeypatch):
    deployer = CodexDeployer(SimpleNamespace(config=CodexConfig(provider="chatgpt"), work_dir=tmp_path))
    deployer._npm_path = "npm.cmd"
    deployer._is_windows = True
    logs_dir = tmp_path / "npm-logs"
    debug_log = logs_dir / "test-debug-0.log"

    def time_out(command, *, timeout, **_kwargs):
        assert f"--logs-dir={logs_dir}" in command
        debug_log.write_text("silly fetch manifest @openai/codex@0.171.0\n", encoding="utf-8")
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr("ale_run.agents.codex.deployer.subprocess.run", time_out)

    with pytest.raises(subprocess.TimeoutExpired):
        await deployer._npm_install_codex("0.171.0")

    assert "fetch manifest" in debug_log.read_text(encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize("codex_path", [None, r"C:\Users\User\AppData\Roaming\npm\codex.cmd"])
async def test_windows_npm_prefix_timeout_after_install(tmp_path, monkeypatch, codex_path):
    deployer = CodexDeployer(SimpleNamespace(config=CodexConfig(provider="chatgpt"), work_dir=tmp_path))
    deployer._npm_path = "npm.cmd"
    deployer._is_windows = True
    timeout = subprocess.TimeoutExpired(["npm.cmd", "prefix", "-g"], 60)
    run = Mock(side_effect=[subprocess.CompletedProcess([], 0), timeout])
    monkeypatch.setattr("ale_run.agents.codex.deployer.subprocess.run", run)
    monkeypatch.setattr("ale_run.agents.codex.deployer.shutil.which", lambda _: codex_path)

    if codex_path is None:
        with pytest.raises(subprocess.TimeoutExpired):
            await deployer._npm_install_codex("0.171.0")
    else:
        await deployer._npm_install_codex("0.171.0")
