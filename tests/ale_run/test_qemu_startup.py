from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ale_run.agents.dummy.config import DummyConfig
from ale_run.agents.dummy.deployer import DummyDeployer
from ale_run.base_interface import SandboxSpec
from ale_run.environments import qemu_control
from ale_run.environments.providers import gcloud, qemu
from ale_run.orchestration import lifecycle
from ale_run.orchestration.experiment_spec import AgentSpec, RunUnit


@pytest.fixture
def provider(tmp_path, monkeypatch):
    disk = tmp_path / "base.qcow2"
    disk.write_bytes(b"fixture")
    snapshot = {
        "image": "ale-win10",
        "disk_source": str(disk),
        "root": str(tmp_path / "qemu"),
        "ready_timeout_s": 1,
        "readiness_poll_interval_s": 0.05,
    }
    provider = qemu.QemuProvider({"snapshots": {"fake": snapshot}})
    provider._preflight_done = True
    for method in ("_create_overlay", "_start_container", "_configure_hairpin_nat"):
        monkeypatch.setattr(provider, method, AsyncMock())
    monkeypatch.setattr(qemu, "_get_host_port", AsyncMock(return_value=15000))
    monkeypatch.setattr(qemu, "_wait_for_container_exit", lambda name: asyncio.sleep(60))
    monkeypatch.setattr(qemu, "_run_docker", AsyncMock(return_value=(0, "boot log", "")))
    monkeypatch.setattr(qemu, "_remove_container", AsyncMock())
    monkeypatch.setattr(qemu_control, "docker_query", AsyncMock(return_value={"stdout": "{}"}))
    return provider


@pytest.mark.asyncio
@pytest.mark.parametrize("screen_error", [False, True])
async def test_timeout_preserves_evidence_before_cleanup(provider, tmp_path, monkeypatch, screen_error):
    monkeypatch.chdir(tmp_path)
    task = tmp_path / "tasks/demo/test"
    task.mkdir(parents=True)
    (task / "main.py").write_text("value = 1\n")
    monkeypatch.setattr(lifecycle, "resolve_agent", lambda spec: (DummyDeployer, DummyConfig))
    meta = {"description": "test", "snapshot_name": "fake", "os_type": "windows"}
    monkeypatch.setattr(lifecycle, "TaskLoader", lambda path: SimpleNamespace(load=lambda i: meta))
    monkeypatch.setattr(gcloud, "_probe_cua", lambda url, payload: (False, "connection reset"))
    png = b"\x89PNG\r\n\x1a\nfixture"
    saved = []

    async def query(name, *, screenshot=False):
        if not screenshot:
            return {"status": {"running": True}}
        if screen_error:
            raise TimeoutError("no QMP response")
        storage = provider._start_container.await_args.kwargs["storage_dir"]
        (storage / "ale-startup.png").write_bytes(png)
        return {"captured_at": time.time()}

    async def remove(name):
        saved.extend(tmp_path.rglob("diagnostics/startup.json"))

    monkeypatch.setattr(qemu_control, "query_qmp", query)
    monkeypatch.setattr(qemu, "_remove_container", remove)
    result = await lifecycle.run_one_unit(
        unit=RunUnit("fake", AgentSpec("fake", "fake", executor="sandbox"), "demo/test", 0),
        router=SimpleNamespace(provider_for=lambda snapshot: provider),
        output_root=tmp_path,
    )
    assert result.status == "failed"
    assert "did not become ready" in result.error
    assert len(saved) == 1
    assert not provider._start_container.await_args.kwargs["storage_dir"].exists()
    report = json.loads(saved[0].read_text())
    assert report["probe_history"][-1]["error"] == "connection reset"
    assert str(saved[0].parent) in result.error
    assert json.loads(saved[0].with_name("qemu.json").read_text())["qmp"]["status"]["running"]
    screen = saved[0].with_name("novnc.png")
    if screen_error:
        assert "no QMP response" in report["screen"]["error"]
        assert not screen.exists()
    else:
        assert report["screen"]["captured_at"] < report["timed_out_at"]
        assert screen.read_bytes() == png


@pytest.mark.asyncio
async def test_ready_cancels_scheduled_screenshot(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(gcloud, "_probe_cua", lambda url, payload: (True, ""))
    query = AsyncMock()
    monkeypatch.setattr(qemu_control, "query_qmp", query)
    destination = tmp_path / "diagnostics"
    await provider.acquire(SandboxSpec(snapshot="fake", os="windows", diagnostics_dir=destination))
    await asyncio.sleep(0.55)
    query.assert_not_awaited()
    assert not destination.exists()


@pytest.mark.asyncio
async def test_unwritable_output_and_failed_logs_preserve_cua_error(provider, tmp_path, monkeypatch):
    destination = tmp_path / "diagnostics"
    destination.write_text("not a directory")
    monkeypatch.setattr(qemu, "_wait_cua_or_container_exit", AsyncMock(return_value=False))
    monkeypatch.setattr(qemu_control, "docker_query", AsyncMock(side_effect=TimeoutError()))
    with pytest.raises(RuntimeError, match="CUA server at .* did not become ready"):
        await provider.acquire(SandboxSpec(snapshot="fake", os="windows", diagnostics_dir=destination))
    qemu._remove_container.assert_awaited_once()
    assert not provider._start_container.await_args.kwargs["storage_dir"].exists()
