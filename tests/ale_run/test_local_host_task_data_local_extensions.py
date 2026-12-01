from __future__ import annotations

import base64
import io
import random
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from ale_run.base_interface import TaskDataSpec
from ale_run.environments.task_data import local_host


class _Sandbox:
    task_data_root = "/task-data"

    def __init__(
        self,
        *,
        provider: str = "proxmox",
        is_linux: bool = True,
        existing_paths: set[str] | None = None,
    ) -> None:
        self.id = "sandbox-123"
        self.is_linux = is_linux
        self.metadata = {"provider": provider}
        self.existing_paths = existing_paths or set()
        self.commands: list[str] = []
        self.created: list[str] = []
        self.removed: list[list[str]] = []
        self.uploads: dict[str, bytes] = {}

    async def mkdir(self, path: str) -> None:
        self.created.append(path)

    async def rm(self, paths: list[str]) -> None:
        self.removed.append(paths)

    async def write_file(self, path: str, content: bytes) -> None:
        self.uploads[path] = content

    async def exists(self, path: str) -> bool:
        return path in self.existing_paths

    async def run_command(
        self,
        command: str,
        *,
        timeout: float = 60,
    ) -> SimpleNamespace:
        _ = timeout
        self.commands.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    async def list_dir(self, path: str) -> list[dict[str, str]]:
        _ = path
        return [{"relpath": "results.json"}]


def _task_data() -> TaskDataSpec:
    return TaskDataSpec(
        requires_task_data=True,
        domain_name="demo",
        task_name="hello",
        variant_name="base",
    )


def _write_task_data(root: Path) -> Path:
    task = root / "demo" / "hello" / "base"
    (task / "input").mkdir(parents=True)
    (task / "input" / "question.txt").write_text("question", encoding="utf-8")
    (task / "software").mkdir()
    (task / "software" / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (task / "reference").mkdir()
    (task / "reference" / "answer.txt").write_text("answer", encoding="utf-8")
    return task


def _uploaded_archive(sandbox: _Sandbox) -> tarfile.TarFile:
    chunks = [
        content
        for path, content in sorted(sandbox.uploads.items())
        if "/part-" in path.replace("\\", "/")
    ]
    return tarfile.open(fileobj=io.BytesIO(b"".join(chunks)), mode="r:gz")


@pytest.mark.asyncio
async def test_proxmox_stages_only_input_and_software_before_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_task_data(tmp_path)
    monkeypatch.setattr(local_host, "_PROXMOX_UPLOAD_CHUNK_BYTES", 16)
    sandbox = _Sandbox()

    report = await local_host.stage_input(
        sandbox,
        _task_data(),
        source=f"local:{tmp_path}",
    )

    assert report == {"staged": ["input", "software"], "source": "local"}
    assert len(sandbox.uploads) > 1
    with _uploaded_archive(sandbox) as archive:
        names = set(archive.getnames())
    assert "input/question.txt" in names
    assert "software/run.sh" in names
    assert not any(name.startswith("reference") for name in names)
    assert any("tar -xzf" in command for command in sandbox.commands)
    assert any(
        paths
        == [
            "/task-data/demo/hello/base/input",
            "/task-data/demo/hello/base/software",
            "/task-data/demo/hello/base/output",
            "/task-data/demo/hello/base/reference",
        ]
        for paths in sandbox.removed
    )
    assert sandbox.removed[-1][0].startswith("/task-data/demo/hello/base/.ale-local-stage-")


@pytest.mark.asyncio
async def test_static_cua_stages_fresh_data_and_hides_stale_reference(
    tmp_path: Path,
) -> None:
    _write_task_data(tmp_path)
    sandbox = _Sandbox(provider="static")

    report = await local_host.stage_input(
        sandbox,
        _task_data(),
        source=f"local:{tmp_path}",
    )

    assert report == {"staged": ["input", "software"], "source": "local"}
    assert sandbox.removed[0] == [
        "/task-data/demo/hello/base/input",
        "/task-data/demo/hello/base/software",
        "/task-data/demo/hello/base/output",
        "/task-data/demo/hello/base/reference",
    ]
    with _uploaded_archive(sandbox) as archive:
        names = set(archive.getnames())
    assert "input/question.txt" in names
    assert "software/run.sh" in names
    assert not any(name.startswith("reference") for name in names)


@pytest.mark.asyncio
async def test_static_cua_splits_large_input_below_proxy_request_size(
    tmp_path: Path,
) -> None:
    task = _write_task_data(tmp_path)
    payload = random.Random(0).randbytes(1_200_000)
    (task / "input" / "asset.bin").write_bytes(payload)
    sandbox = _Sandbox(provider="static")

    await local_host.stage_input(sandbox, _task_data(), source=f"local:{tmp_path}")

    assert len(sandbox.uploads) > 1
    assert all(len(chunk) <= local_host._STATIC_UPLOAD_CHUNK_BYTES
               for chunk in sandbox.uploads.values())
    with _uploaded_archive(sandbox) as archive:
        assert archive.extractfile("input/asset.bin").read() == payload


@pytest.mark.asyncio
async def test_proxmox_stages_reference_only_after_agent(tmp_path: Path) -> None:
    _write_task_data(tmp_path)
    sandbox = _Sandbox()

    report = await local_host.stage_reference(
        sandbox,
        _task_data(),
        source=f"local:{tmp_path}",
    )

    assert report == {"staged": ["reference"], "source": "local"}
    with _uploaded_archive(sandbox) as archive:
        names = set(archive.getnames())
    assert "reference/answer.txt" in names
    assert not any(name.startswith("input") for name in names)
    assert sandbox.removed[0] == ["/task-data/demo/hello/base/reference"]


@pytest.mark.asyncio
async def test_local_reference_takes_priority_over_baked_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_task_data(tmp_path)
    monkeypatch.delenv("ALE_REFERENCE_ARCHIVE_PASSWORD", raising=False)
    sandbox = _Sandbox(
        existing_paths={"/task-data/demo/hello/base/reference.7z"},
    )

    report = await local_host.stage_reference(
        sandbox,
        _task_data(),
        source=f"local:{tmp_path}",
    )

    assert report == {"staged": ["reference"], "source": "local"}
    assert not any("7z x" in command for command in sandbox.commands)


@pytest.mark.asyncio
async def test_missing_local_reference_falls_back_to_baked_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _write_task_data(tmp_path)
    (task / "reference" / "answer.txt").unlink()
    (task / "reference").rmdir()
    monkeypatch.setenv("ALE_REFERENCE_ARCHIVE_PASSWORD", "host-only-password")
    sandbox = _Sandbox(
        existing_paths={"/task-data/demo/hello/base/reference.7z"},
    )

    report = await local_host.stage_reference(
        sandbox,
        _task_data(),
        source=f"local:{tmp_path}",
    )

    assert report == {
        "staged": ["reference"],
        "source": "baked_in_sandbox",
        "decrypted_from": "reference.7z",
    }
    assert any("7z x" in command for command in sandbox.commands)
    assert any("host-only-password" in command for command in sandbox.commands)


@pytest.mark.asyncio
async def test_missing_local_and_baked_reference_skips_cleanly(tmp_path: Path) -> None:
    task = _write_task_data(tmp_path)
    (task / "reference" / "answer.txt").unlink()
    (task / "reference").rmdir()
    sandbox = _Sandbox()

    report = await local_host.stage_reference(
        sandbox,
        _task_data(),
        source=f"local:{tmp_path}",
    )

    assert report == {"skipped": True, "reason": "no_reference_7z"}


@pytest.mark.asyncio
async def test_proxmox_windows_reassembles_chunks_in_name_order(
    tmp_path: Path,
) -> None:
    _write_task_data(tmp_path)
    sandbox = _Sandbox(is_linux=False)

    await local_host.stage_input(
        sandbox,
        _task_data(),
        source=f"local:{tmp_path}",
    )

    encoded = sandbox.commands[0].rsplit(" ", 1)[-1]
    script = base64.b64decode(encoded).decode("utf-16-le")
    assert "Sort-Object Name" in script
    assert "tar.exe -xzf" in script


@pytest.mark.asyncio
async def test_local_source_preserves_docker_cp_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _write_task_data(tmp_path)
    sandbox = _Sandbox(provider="docker")
    copies: list[tuple[str, str, str]] = []

    async def fake_docker_cp(src: str, target, dst: str) -> None:
        copies.append((src, target.id, dst))

    monkeypatch.setattr(local_host, "_docker_cp", fake_docker_cp)

    report = await local_host.stage_input(
        sandbox,
        _task_data(),
        source=f"local:{tmp_path}",
    )

    assert report == {"staged": ["input", "software"], "source": "local"}
    assert copies == [
        (
            f"{task / 'input'}/.",
            "sandbox-123",
            "/task-data/demo/hello/base/input",
        ),
        (
            f"{task / 'software'}/.",
            "sandbox-123",
            "/task-data/demo/hello/base/software",
        ),
    ]
    assert sandbox.uploads == {}


@pytest.mark.asyncio
async def test_local_source_still_rejects_unknown_provider(tmp_path: Path) -> None:
    _write_task_data(tmp_path)
    sandbox = _Sandbox(provider="unknown")

    with pytest.raises(NotImplementedError, match="Docker, QEMU, Proxmox, and static"):
        await local_host.stage_input(
            sandbox,
            _task_data(),
            source=f"local:{tmp_path}",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("is_linux", [True, False])
async def test_qemu_stages_binary_unicode_inputs_without_references(
    tmp_path: Path, is_linux: bool,
) -> None:
    task = _write_task_data(tmp_path)
    payload = random.Random(1).randbytes(1_200_000)
    (task / "input" / "图像 with space.bin").write_bytes(payload)
    (task / "reference.7z").write_bytes(b"hidden encrypted reference")
    sandbox = _Sandbox(provider="qemu", is_linux=is_linux)
    if not is_linux:
        sandbox.task_data_root = r"E:\agenthle"

    report = await local_host.stage_input(sandbox, _task_data(), source=f"local:{tmp_path}")

    assert report == {"staged": ["input", "software"], "source": "local"}
    assert len(sandbox.uploads) > 1
    assert all(len(chunk) <= local_host._QEMU_UPLOAD_CHUNK_BYTES
               for chunk in sandbox.uploads.values())
    with _uploaded_archive(sandbox) as archive:
        assert archive.extractfile("input/图像 with space.bin").read() == payload
        assert "software/run.sh" in archive.getnames()
        assert not any(name.startswith("reference") for name in archive.getnames())
    assert len(sandbox.removed[0]) == 4  # input/software/output/stale reference
    assert ".ale-local-stage-" in sandbox.removed[-1][0]
    if not is_linux:
        script = base64.b64decode(sandbox.commands[0].rsplit(" ", 1)[-1]).decode("utf-16-le")
        assert "$ErrorActionPreference = 'Stop'" in script
        assert "Sort-Object Name" in script
        assert "E:\\agenthle\\demo\\hello\\base" in script
        assert "tar.exe -xzf" in script


@pytest.mark.asyncio
@pytest.mark.parametrize("is_linux", [True, False])
async def test_qemu_stages_plain_reference_only_for_evaluation(
    tmp_path: Path, is_linux: bool,
) -> None:
    _write_task_data(tmp_path)
    sandbox = _Sandbox(provider="qemu", is_linux=is_linux)
    report = await local_host.stage_reference(sandbox, _task_data(), source=f"local:{tmp_path}")
    assert report == {"staged": ["reference"], "source": "local"}
    with _uploaded_archive(sandbox) as archive:
        assert archive.extractfile("reference/answer.txt").read() == b"answer"
        assert not any(name.startswith(("input", "software")) for name in archive.getnames())


@pytest.mark.asyncio
async def test_qemu_uploads_host_reference_archive_before_decrypting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ale_run.environments.task_data import baked_in_sandbox

    task = _write_task_data(tmp_path)
    (task / "reference" / "answer.txt").unlink()
    (task / "reference").rmdir()
    archive_bytes = b"encrypted reference bytes"
    (task / "reference.7z").write_bytes(archive_bytes)
    sandbox = _Sandbox(provider="qemu", is_linux=False)

    async def decrypt(target, task_data, *, source):
        assert target is sandbox
        with _uploaded_archive(sandbox) as archive:
            assert archive.getnames() == ["reference.7z"]
            assert archive.extractfile("reference.7z").read() == archive_bytes
        return {"staged": ["reference"], "decrypted_from": "reference.7z"}

    monkeypatch.setattr(baked_in_sandbox, "stage_reference", decrypt)
    report = await local_host.stage_reference(sandbox, _task_data(), source=f"local:{tmp_path}")
    assert report == {
        "staged": ["reference"], "decrypted_from": "reference.7z", "source": "local",
    }


@pytest.mark.asyncio
async def test_qemu_extraction_failure_propagates_and_cleans_upload(tmp_path: Path) -> None:
    _write_task_data(tmp_path)
    sandbox = _Sandbox(provider="qemu", is_linux=False)

    async def fail(command, *, timeout=60):
        return SimpleNamespace(returncode=2, stdout="", stderr="tar failed")

    sandbox.run_command = fail
    with pytest.raises(RuntimeError, match="CUA local task extraction failed.*tar failed"):
        await local_host.stage_input(sandbox, _task_data(), source=f"local:{tmp_path}")
    assert ".ale-local-stage-" in sandbox.removed[-1][0]


@pytest.mark.asyncio
async def test_docker_uploads_host_reference_archive_only_for_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ale_run.environments.task_data import baked_in_sandbox

    task = _write_task_data(tmp_path)
    (task / "reference" / "answer.txt").unlink()
    (task / "reference").rmdir()
    (task / "reference.7z").write_bytes(b"encrypted reference")
    sandbox = _Sandbox(provider="docker")
    copies = []

    async def copy(src, target, dst):
        assert target is sandbox
        copies.append((src, dst))

    async def mkdir(target, dst):
        await target.mkdir(dst)

    async def decrypt(target, task_data, *, source):
        assert copies[-1] == (
            str(task / "reference.7z"), "/task-data/demo/hello/base/reference.7z",
        )
        return {"staged": ["reference"], "decrypted_from": "reference.7z"}

    monkeypatch.setattr(local_host, "_docker_cp", copy)
    monkeypatch.setattr(local_host, "_docker_mkdir", mkdir)
    monkeypatch.setattr(baked_in_sandbox, "stage_reference", decrypt)
    await local_host.stage_input(sandbox, _task_data(), source=f"local:{tmp_path}")
    assert not any(src.endswith("reference.7z") for src, _ in copies)
    report = await local_host.stage_reference(sandbox, _task_data(), source=f"local:{tmp_path}")
    assert report["source"] == "local"


@pytest.mark.asyncio
async def test_qemu_resolves_host_package_entry_symlinks(tmp_path: Path) -> None:
    package = _write_task_data(tmp_path / "package")
    source = tmp_path / "mapped"
    canonical = source / "demo/hello/base"
    canonical.mkdir(parents=True)
    for name in ("input", "software", "reference"):
        (canonical / name).symlink_to(package / name, target_is_directory=True)
    sandbox = _Sandbox(provider="qemu", is_linux=False)

    await local_host.stage_input(sandbox, _task_data(), source=f"local:{source}")
    with _uploaded_archive(sandbox) as archive:
        assert archive.getmember("input").isdir()
        assert archive.getmember("software").isdir()
        assert archive.extractfile("input/question.txt").read() == b"question"
        assert not any(name.startswith("reference") for name in archive.getnames())
    sandbox.uploads.clear()
    await local_host.stage_reference(sandbox, _task_data(), source=f"local:{source}")
    with _uploaded_archive(sandbox) as archive:
        assert archive.getmember("reference").isdir()
        assert archive.extractfile("reference/answer.txt").read() == b"answer"
