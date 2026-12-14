from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from ale_run.environments.providers import qemu


@pytest.mark.parametrize("profile", ["", "unconfined", "a b", "a/b", ["profile"], 42])
def test_rejects_invalid_apparmor_profile(profile: object) -> None:
    with pytest.raises(ValueError, match="confined AppArmor profile"):
        qemu.QemuProvider({"snapshots": {"test": {
            "image": "ale-win10", "disk_source": "/guest.qcow2",
            "apparmor_profile": profile,
        }}})


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", [None, "ale-qemu-runner"])
async def test_named_profile_is_passed_to_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str | None,
) -> None:
    provider = qemu.QemuProvider({"snapshots": {"test": {
        "image": "ale-win10", "disk_source": "/guest.qcow2",
        "apparmor_profile": profile,
    }}})
    run = AsyncMock(return_value=(0, "", ""))
    monkeypatch.setattr(qemu, "_run_docker", run)
    await provider._start_container(
        snapshot=provider.config.snapshots["test"], name="test-vm", task_id="test",
        guest_os="windows", base_qcow2=tmp_path / "base.qcow2",
        storage_dir=tmp_path / "storage", exchange_dir=tmp_path / "exchange",
        cua_port=5000, vcpus=4, memory_gb=8,
    )
    args = run.call_args.args
    if profile:
        index = args.index("--security-opt")
        assert args[index + 1] == "apparmor=ale-qemu-runner"
    else:
        assert "--security-opt" not in args
    assert "--privileged" not in args
