import asyncio
from unittest.mock import AsyncMock

import pytest

from ale_run.base_interface import SandboxSpec
from ale_run.environments.providers import docker


def test_namespace_security_options_default_off():
    config = docker.DockerProvider({}).config
    assert config.apparmor_unconfined is False
    assert config.seccomp_unconfined is False
    assert config.systempaths_unconfined is False


@pytest.mark.parametrize("option", ["seccomp_unconfined", "systempaths_unconfined"])
@pytest.mark.parametrize("value", ["false", "true", 1, None])
def test_namespace_security_options_require_booleans(option, value):
    with pytest.raises(TypeError, match=option):
        docker.DockerProvider({option: value})


@pytest.mark.parametrize("enabled", [True, False])
def test_bwrap_security_options_reach_docker_only_when_enabled(monkeypatch, enabled):
    observed = []

    async def start(name, args, cpus):
        observed.extend(args)
        return "container-id", "0"

    monkeypatch.setattr(docker, "_start_container", start)
    monkeypatch.setattr(docker, "_ensure_task_numpy", AsyncMock())
    monkeypatch.setattr(docker, "_get_image_provenance", AsyncMock(return_value={}))
    monkeypatch.setattr(docker, "_get_host_port", AsyncMock(return_value=12345))
    monkeypatch.setattr(docker, "_wait_cua_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(docker, "_get_resource_limits", AsyncMock(return_value={}))
    provider = docker.DockerProvider({
        "image": "ale-ubuntu22-docker", "cpus": 1,
        "apparmor_unconfined": enabled,
        "seccomp_unconfined": enabled,
        "systempaths_unconfined": enabled,
    })
    asyncio.run(provider.acquire(SandboxSpec(snapshot="test")))
    options = [observed[i + 1] for i, arg in enumerate(observed) if arg == "--security-opt"]
    assert options == (["apparmor=unconfined", "seccomp=unconfined", "systempaths=unconfined"] if enabled else [])
    assert "--privileged" not in observed
