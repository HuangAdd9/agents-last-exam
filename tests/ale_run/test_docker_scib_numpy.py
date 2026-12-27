from unittest.mock import AsyncMock

import pytest

from ale_run.environments.providers import docker


@pytest.mark.parametrize("reference", [
    "ale/base-life-scib-atlas-integration:auto-eb3b84a7eb8a",
    "ghcr.io/huangadd9/ale-gen-base-life-scib-atlas-integration@sha256:" + "a" * 64,
    "ghcr.io/huangadd9/ale-gen-base-life-scib-atlas-integration:latest",
])
async def test_scib_keeps_native_numpy_for_local_and_registry_references(monkeypatch, reference):
    command = AsyncMock(side_effect=AssertionError("scIB must not receive a NumPy replacement"))
    monkeypatch.setattr(docker, "_run_docker", command)
    await docker._ensure_task_numpy("task", reference)
    command.assert_not_awaited()


async def test_other_registry_images_still_check_numpy(monkeypatch):
    command = AsyncMock(return_value=(0, "", ""))
    monkeypatch.setattr(docker, "_run_docker", command)
    await docker._ensure_task_numpy("task", "ghcr.io/huangadd9/ale-gen/graphics-publishing:latest")
    command.assert_awaited_once_with(
        "exec", "task", "/opt/cua-server/.venv/bin/python", "-c", "import numpy",
    )
