from unittest.mock import AsyncMock

import pytest

from ale_run.base_interface import SandboxSpec
from ale_run.environments import images
from ale_run.environments.providers import docker
from ale_run.orchestration.config_loader import _build_per_snapshot_env
from ale_run.orchestration.factory import EnvironmentRouter


def test_workbench_startup_and_security_are_snapshot_local():
    env = _build_per_snapshot_env({"snapshots": {
        "old": {"provider": "docker", "image": "ale-ubuntu22-docker"},
        "new": {"provider": "docker", "image": "ale-ubuntu22-docker", "docker": {
            "entrypoint": "/dockerstartup/custom.sh", "apparmor_unconfined": True,
            "seccomp_unconfined": True, "systempaths_unconfined": True,
        }},
    }}, "environment.yaml")
    router = EnvironmentRouter(env)
    old = router.provider_for("old").config
    new = router.provider_for("new").config
    assert (old.entrypoint, old.apparmor_unconfined, old.seccomp_unconfined,
            old.systempaths_unconfined) == ("", False, False, False)
    assert (new.entrypoint, new.apparmor_unconfined, new.seccomp_unconfined,
            new.systempaths_unconfined) == ("/dockerstartup/custom.sh", True, True, True)


@pytest.mark.parametrize("option", ["seccomp_unconfined", "systempaths_unconfined"])
def test_security_switches_reject_text_booleans(option):
    with pytest.raises(TypeError, match=option):
        docker.DockerProvider({option: "false"})


@pytest.mark.asyncio
@pytest.mark.parametrize("custom", [False, True])
async def test_workbench_uses_requested_entrypoint_and_security(monkeypatch, custom):
    start = AsyncMock(return_value=("container-id", "0"))
    monkeypatch.setattr(docker, "_start_container", start)
    monkeypatch.setattr(docker, "_ensure_task_numpy", AsyncMock())
    monkeypatch.setattr(docker, "_get_image_provenance", AsyncMock(return_value={}))
    monkeypatch.setattr(docker, "_get_host_port", AsyncMock(return_value=32000))
    monkeypatch.setattr(docker, "_wait_cua_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(docker, "_get_resource_limits", AsyncMock(return_value={}))
    provider = docker.DockerProvider({
        "image": "ale-ubuntu22-docker", "cpus": 1, "memory": "1g",
        "entrypoint": "/dockerstartup/custom.sh" if custom else "",
        "seccomp_unconfined": custom, "systempaths_unconfined": custom,
    })
    await provider.acquire(SandboxSpec(snapshot="test"))
    args = start.await_args.args[1]
    expected = "/dockerstartup/custom.sh" if custom else images.get("ale-ubuntu22-docker").docker_entrypoint
    assert args[args.index("--entrypoint") + 1] == expected
    assert ("seccomp=unconfined" in args) is custom
    assert ("systempaths=unconfined" in args) is custom
    assert "--privileged" not in args
